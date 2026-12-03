# 基准测试

`bench/` 提供离线推理、异步并发请求、投机解码对照和 profiling 工具。
结果 JSON 保存在 `results/bench/`，包含环境、配置、逐次测量和汇总指标。

## 测量配置

下表为仓库记录的成品配置测量结果：RTX 4060 Laptop 8 GB，Qwen3-0.6B BF16，
Python 3.11、PyTorch 2.8.0+cu128、FlashAttention 2.8.3.post1、Transformers 5.19.0。
目标 shape 预热后运行 3 次，使用 cold prefix cache。

| 项目 | MicroInfer | nano-vllm |
| --- | --- | --- |
| 执行 | per-op compile + decode CUDA Graph | 默认 compile + CUDA Graph |
| block size / blocks | 16 / 1024 | 256 / 193 |
| KV token 容量 | 16,384 | 49,408 |
| 采样 | greedy | temperature=0.6 |
| 版本 | 本文所述实现 | `bb823b3e06983d71485a8e1f23715ebd87d98ef8` |

MicroInfer 的 `max_num_prefill_tokens=8192`，离线测试使用
`max_num_seqs=64`、`max_num_batched_tokens=8192`、`max_model_len=4096`。

## Workload

固定 seed=0，token ID 从 `[100, 20000)` 生成。请求使用 `ignore_eos=True`，
每个请求生成固定数量的 token。

| 名称 | 请求数 | prompt 长度 | 输出长度 |
| --- | ---: | ---: | ---: |
| `single-short` | 1 | 128 | 32 |
| `batch8-short` | 8 | 128 | 32 |
| `batch32-mixed` | 32 | 64–384 | 32 |
| `shared-prefix` | 8 | 512 共享 + 32 独有 | 32 |
| `long-prefill` | 1 | 2048 | 32 |

## 指标

- **TTFT**：提交请求到首个 completion token，包含引擎内排队、调度和 prefill。
- **TPOT**：`(最后一个 token 时间 - 第一个 token 时间) / (输出 token 数 - 1)`。
- **ITL**：相邻 token 的到达间隔。
- **output tok/s**：输出 token 总数除以墙钟时间。
- **peak memory**：`torch.cuda.max_memory_allocated`，包含权重、KV 和临时张量。

吞吐取各次运行的中位数；TTFT/TPOT 汇总请求样本的分位数。
离线计时范围是引擎执行，`bench.online` 的计时范围是 AsyncEngine 请求生命周期，
均不包含 HTTP 传输。`cold` 在每次测量前清空前缀缓存，`warm` 保留重复请求的缓存。

## 结果

TTFT/TPOT 表使用 p50，峰值显存以 GB 展示。吞吐比值为 nano-vllm / MicroInfer。

| workload | MicroInfer tok/s | nano-vllm tok/s | nano / MicroInfer |
| --- | ---: | ---: | ---: |
| single-short | 148.3 | 154.1 | 1.04× |
| batch8-short | 906.0 | 974.7 | 1.08× |
| batch32-mixed | 1385.2 | 1412.2 | 1.02× |
| shared-prefix | 918.7 | 927.4 | 1.01× |
| long-prefill | 88.3 | 93.8 | 1.06× |

| workload | MI TTFT | nano TTFT | MI TPOT | nano TPOT | MI peak | nano peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single-short | 15.2 ms | 17.0 ms | 6.5 ms | 6.1 ms | 3.09 GB | 6.58 GB |
| batch8-short | 49.9 ms | 46.5 ms | 7.5 ms | 7.0 ms | 3.11 GB | 6.61 GB |
| batch32-mixed | 376.7 ms | 361.5 ms | 11.5 ms | 11.7 ms | 3.28 GB | 6.78 GB |
| shared-prefix | 19.4 ms | 19.4 ms | 8.4 ms | 8.3 ms | 3.09 GB | 6.59 GB |
| long-prefill | 123.8 ms | 122.9 ms | 7.6 ms | 7.0 ms | 3.14 GB | 6.63 GB |

两组使用不同 KV 池容量，峰值显存应结合容量配置解读；采样设置也不同，
此处比较执行性能，逐 token 正确性由独立数值测试验证。

## 离线复现

在仓库根目录运行，模型路径替换为本地目录。引擎分别在独立进程中执行。

```bash
python -m bench.bench_offline --model models/Qwen3-0.6B \
  --engine microinfer \
  --workloads single-short,batch8-short,batch32-mixed,shared-prefix,long-prefill \
  --block-size 16 --num-blocks 1024 --max-num-prefill-tokens 8192 \
  --compile-ops --use-cuda-graph --runs 3 --warmup 1 \
  --output-dir results/bench/final --tag final

python -m bench.bench_offline --model models/Qwen3-0.6B \
  --engine nano --nano-root /path/to/nano-vllm \
  --runs 3 --warmup 1 --output-dir results/bench/final

python -m bench.bench_offline --model models/Qwen3-0.6B \
  --engine hf --runs 3 --warmup 1 --output-dir results/bench/final

python -m bench.report --input-dir results/bench/final
```

nano-vllm 按可用显存自动分配 KV，实际 block 数记录在结果配置中。
`--cache-mode warm` 测重复 workload 的缓存收益。

消融实验可分别关闭 per-op compile、CUDA Graph、权重打包或混合调度，保持模型、
workload、KV 容量与缓存模式一致。`bench.ablation` 可为测量添加 label 并输出 CSV：

```bash
python -m bench.ablation --model models/Qwen3-0.6B --label eager \
  --runs 3 --warmup 1 --block-size 16 --num-blocks 1024
```

## 在线请求

`bench.online` 通过 AsyncEngine 提交并发请求，报告 TTFT、TPOT、ITL 和吞吐。
以下命令提交 16 个请求，并在 200 ms 后加入 8 个长 prompt：

```bash
python -m bench.online --model models/Qwen3-0.6B \
  --requests 16 --prompt-len 128 --output-len 64 \
  --late-requests 8 --late-prompt-len 2048 --late-after-ms 200 \
  --max-num-seqs 64 --max-num-batched-tokens 4096 \
  --max-num-prefill-tokens 512 --block-size 16 --num-blocks 1024 \
  --use-cuda-graph --output results/bench/online.json
```

使用 `--no-mixed-batch` 对照 prefill-first，修改 `--max-num-prefill-tokens`
观察 chunk 大小与延迟的关系。HTTP API 见 [调度与服务](serving.md)，
draft 接受率与吞吐对照见 [投机解码](speculative-decoding.md)。

## Profiling

```bash
python -m bench.profile_runner --model models/Qwen3-0.6B \
  --workload single-short --max-tokens 8 --block-size 16 --num-blocks 1024 \
  --use-cuda-graph --export torch

python -m bench.profile_runner --model models/Qwen3-0.6B \
  --workload single-short --max-tokens 1 --block-size 16 --num-blocks 1024 \
  --use-cuda-graph --export nsys
```

`torch` 导出 Chrome/Perfetto JSON 和 TensorBoard trace；`nsys` 导出
`.nsys-rep`，由 Nsight Systems 打开。trace 用于分析 launch、同步、拷贝与 kernel
分布，吞吐由关闭 profiler 的 benchmark 测量。

JSON 的 `meta` 保存环境与配置，`workload` 保存请求形状，`runs` 保存逐次测量，
`summary` 保存汇总结果。原始产物位于 Git 忽略的 `results/`。
