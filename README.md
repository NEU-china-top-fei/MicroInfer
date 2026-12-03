# MicroInfer

MicroInfer 是一个参考 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的轻量级
Qwen3 推理引擎，支持 CPU 与单卡 CUDA。
模型计算、调度和 KV 缓存由本项目实现，Transformers 用于 tokenizer 加载和独立数值验证。

## 功能

- 单进程连续批处理、decode 优先的混合 batch 与 chunked prefill
- 分页 KV 缓存、LRU 前缀复用、内存压力下的抢占重算
- Qwen3 GQA、Q/K RMSNorm、split-half RoPE 与 SwiGLU
- 温度采样、贪心生成、EOS / 长度停止与取消请求
- 本地 safetensors 权重加载，支持 tied embeddings
- CPU 参考实现与可选的 FlashAttention 后端
- 可复现离线 benchmark（TTFT、TPOT、吞吐、显存），含 HF 与 nano-vllm 基线
- 可选 decode CUDA Graph / decode-only `torch.compile`
- 任意 2 的幂 block size：大 block 走 FlashAttention 分页 kernel，小 block 走
  Triton paged decode（低并发时 split-K）与 paged prefill，长全量 prompt 回退到
  gather + varlen FlashAttention
- AsyncEngine 流式输出、请求取消、背压与混合调度
- greedy n-gram 与 draft-model 投机解码（opt-in），draft 可层裁剪并复用 paged KV/CUDA Graph
- 可选 per-op `torch.compile`（RMSNorm/SwiGLU/RoPE），可与 CUDA Graph 共存
- OpenAI 兼容 HTTP 服务（completions/chat/SSE/health/Prometheus metrics）

默认采用 eager 执行，可开启 decode-only compile，或组合 per-op compile 与 CUDA Graph。
模型范围为 dense Qwen3，使用标准 RoPE 和全局注意力。

## 安装

需要 Python 3.10+ 和 PyTorch 2.8+。先安装适合机器的 PyTorch CPU/CUDA 版本，再在仓库目录运行：

```bash
python -m pip install -e '.[hf]'
```

开发和测试环境：

```bash
python -m pip install -e '.[hf,test]'
python -m pytest -q
```

HTTP 服务需要额外依赖：

```bash
python -m pip install -e '.[hf,serve]'
```

CUDA Attention 按输入布局选择 FlashAttention 或 Triton，CPU 使用 PyTorch 后端。
FlashAttention 单独安装；后端选择见 [Attention](docs/attention.md)。

## 快速开始

准备本地 dense Qwen3 模型目录，包含 `config.json`、tokenizer 文件和 safetensors 权重。
以下示例中的 `models/Qwen3-0.6B` 应替换为自己的模型路径；模型文件不纳入仓库。

```python
from microinfer import LLM, SampleParameter

llm = LLM.from_pretrained(
    "models/Qwen3-0.6B",
    device="cuda",
    dtype="bfloat16",
    block_size=16,
    num_blocks=64,
)
outputs = llm.generate(
    ["Hello, my name is", "The capital of France is"],
    SampleParameter(max_tokens=16, greedy=True),
    use_tqdm=False,
)
print(outputs)  # [{"text": ..., "token_ids": [...]}, ...]
```

CPU 运行使用 `device="cpu", dtype="float32"`。
也可通过命令行执行，重复 `--prompt` 可以构造一个批次：

```bash
python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Hello, my name is' --max-tokens 16 --greedy --device cuda

# 重复/复制/模板类输出可开启 greedy n-gram 投机解码
python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Repeat exactly: ...' --max-tokens 32 --greedy \
  --block-size 16 --num-blocks 1024 --use-speculative
```

不下载模型的端到端示例：

```bash
python examples/tiny_engine.py
```

启动 OpenAI 兼容服务：

```bash
python -m microinfer.serve --model models/Qwen3-0.6B \
  --block-size 16 --num-blocks 1024 --use-cuda-graph

# 可选：开启 greedy 投机解码
# python -m microinfer.serve ... --use-speculative

curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":16,"stream":true}'
```

`/health` 返回队列/KV 状态，`/metrics` 输出 Prometheus text。详细设计见
[调度与服务](docs/serving.md)。

## 接口约定

- `generate` 接受文本列表或 `list[list[int]]`，结果保持输入顺序。
- 采样参数可以是共享的 `SampleParameter`，也可以是逐请求列表。
- `max_tokens` 为生成上限，EOS 或上下文容量可能使请求提前结束。
- `temperature` 必须为有限正数；贪心模式使用 `greedy=True`。
- 输入按原始文本处理，不自动添加 chat template。对话可先由 tokenizer 的
  `apply_chat_template` 转为 token 列表，再传入引擎。
- 模型和 tokenizer 从本地目录加载。
- 已构造模型可通过 `LLM.from_model(model, tokenizer, ...)` 组装引擎。
- `LLM.generate` 是同步接口；并发请求和流式输出使用 `AsyncEngine` 或 HTTP 服务。

单请求的 prompt 与 completion 总长度上限为
`min(engine.max_model_len, num_blocks * block_size)`。
增加 `num_blocks` 可以扩大 KV 池，也会增加内存或显存占用。

## 项目结构

```text
microinfer/
  config/       模型、调度与采样配置
  engine/       请求状态、LRU 块管理、混合调度、异步执行
  layer/        模型算子与 attention 后端
  model/        Qwen3 模型及权重加载
  serve/        OpenAI 兼容 FastAPI 服务与 metrics
  worker/       KV 张量存储
  runner.py     模型执行、metadata 与缓存绑定
  llm.py        同步生成接口
examples/       可运行示例
scripts/        独立参考验证工具
bench/          离线/在线基准、引擎适配与 profiling
tests/          单元、组件、集成测试与测试专用 adapter（tests/support/）
docs/           架构与基准文档
```

## 测试与参考验证

```bash
python -m pytest -q
python -m pytest tests/integration -q
python -m pytest -m cuda -q
python scripts/verify_checkpoint.py --model models/Qwen3-0.6B \
  --device cuda --output results/qwen3-verification.json
```

默认测试使用小张量和临时随机 checkpoint；GPU 用例按 CUDA 可用性运行。
独立参考验证覆盖 dense、chunked prefill、decode、前缀复用与贪心生成。
详见 [测试指南](tests/README.md) 和 [架构说明](docs/architecture.md)。

## 性能

RTX 4060 Laptop 8 GB / Qwen3-0.6B BF16，cold cache，3 次运行中位数。
MicroInfer 使用 block size 16、1024 个 KV blocks、per-op compile 与 CUDA Graph。

| workload | MicroInfer tok/s | nano-vllm tok/s | nano / MicroInfer |
| --- | ---: | ---: | ---: |
| single-short | 148.3 | 154.1 | 1.04× |
| batch8-short | 906.0 | 974.7 | 1.08× |
| batch32-mixed | 1385.2 | 1412.2 | 1.02× |
| shared-prefix | 918.7 | 927.4 | 1.01× |
| long-prefill | 88.3 | 93.8 | 1.06× |

nano-vllm 使用 `bb823b3` 的默认 compile + CUDA Graph。两者的 KV 池容量和采样配置
见 [基准测试](docs/benchmarks.md)，其中包含延迟、显存、workload 定义与复现命令。

## 文档

| 文档 | 内容 |
| --- | --- |
| [架构](docs/architecture.md) | 模块边界、生成流程、KV 生命周期与权重加载 |
| [Attention](docs/attention.md) | 后端选择、Triton paged decode、split-K 与 paged prefill |
| [执行优化](docs/compile-and-cuda-graph.md) | 算子编译、静态 buffer、CUDA Graph 与配置组合 |
| [调度与服务](docs/serving.md) | 混合调度、LRU、异步请求、HTTP/SSE 与指标 |
| [投机解码](docs/speculative-decoding.md) | n-gram、draft model、验证与 KV 提交 |
| [基准测试](docs/benchmarks.md) | 性能结果、测量口径、复现和 profiling |
| [测试指南](tests/README.md) | 组件测试、数值对照和本地权重验证 |

## 参考项目

设计参考 nano-vllm，调度策略包含对其实现的改编。相关来源与版权声明见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
