# torch.compile 与 CUDA Graph

MicroInfer 提供 decode forward 编译、单算子编译和 decode CUDA Graph。
编译融合算子，CUDA Graph 则把一组 GPU 操作捕获为可重放的执行图。

## 配置组合

| 配置 | 编译范围 | CUDA Graph |
| --- | --- | --- |
| 默认 eager | 无 | 无 |
| `--use-compile` | decode 的 `model.forward` | 无 |
| `--compile-ops` | RMSNorm、SwiGLU、RoPE 等局部区域 | 可选 |
| `--use-cuda-graph` | 无 | decode batch 分桶 |
| `--compile-ops --use-cuda-graph` | 局部算子融合 | decode batch 分桶 |

`use_compile` 与 `compile_ops`、`use_cuda_graph` 互斥。
完整 prefill forward 使用 eager 编排，其中的算子可由 `compile_ops` 编译。

## 算子与 forward 编译

`use_compile` 使用 `torch.compile(model.forward, dynamic=True, mode="default")`，
只用于 decode。Runner 在编译前预建 RoPE 表，模型各层接收显式 metadata。
FlashAttention 调用作为外部 kernel 边界，Triton paged decode 可由 Dynamo 追踪。

`compile_ops` 分别编译 RMSNorm+residual、SwiGLU 和 RoPE；prefill 还把 Q/K
RMSNorm 与 RoPE 合并为 `_compiled_qk_norm_rope`。native draft 使用相同的算子配置。

QKV 和 gate/up 权重打包减少 GEMM 调用次数，编译则融合归约和逐元素计算。
两者可以同时启用。首次运行编译目标形状，benchmark 在计时前执行 warmup。

## 静态 decode buffer

`_DecodeBuffers` 包含 pinned CPU staging 和复用的 device tensor。每步填充：

- `input_ids`、`positions`；
- `slot_mapping`、`context_lens`；
- 固定宽度的 `block_tables`。

随后通过 `copy_(non_blocking=True)` 更新 device buffer。模型各层复用同一份
metadata，生成 token 最后回传给 CPU 调度器。

## CUDA Graph

### Batch 分桶与 padding

KV cache 绑定后，Runner 按 batch bucket 捕获 decode 图。实际 batch 向上取整到
对应 bucket，例如 3 个请求使用 4 行。每个 bucket 保存固定地址的输入、logits、
贪心 token buffer 和 `CUDAGraph`，各 bucket 共享 graph pool。

padding 行写入额外的 pad block，该块独立于 BlockManager 管理的请求缓存；
返回结果时只保留真实请求行。

### 捕获与重放

```text
捕获：预热 kernel / allocator → 创建新 metadata → 捕获 forward、logits 与 argmax
重放：填充 CPU staging → copy 到静态 device buffer → graph.replay → 取真实请求输出
```

copy 与 replay 在同一 stream 上排队。greedy 请求直接使用图内 argmax 的 token；
其他请求使用 logits 采样。

slot 的 block/offset 计算包含在图内。capture 使用新的 metadata，让
`slot_mapping.long()` 和 div/mod 被捕获，replay 时读取更新后的 slot buffer。

### 执行条件

CUDA Graph 使用 CUDA FP16/BF16 和 FlashAttention / Triton paged decode。
head dimension 不超过 256 且为 8 的倍数；FlashAttention 分页路径要求 block size
为 256 的倍数，Triton decode 要求 block size 和 head dimension 为 2 的幂。

图内保持固定 shape 和存储地址，使用 device 数据表达有效长度；host 同步与调度在
图外执行。重新绑定 KV 时清空并重新捕获图。显存开销包括 pad block、graph pool
及各 bucket 的输出 buffer。

## 使用与检查

```bash
python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Hello' --max-tokens 32 --greedy --device cuda \
  --block-size 16 --num-blocks 1024 --compile-ops --use-cuda-graph

python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Hello' --max-tokens 32 --greedy --device cuda \
  --block-size 16 --num-blocks 1024 --use-compile

TORCH_LOGS=graph_breaks python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Hello' --max-tokens 2 --greedy --use-compile

python -m pytest tests/integration/test_cuda_graph.py -q
```

`--debug-mode` 启用 Runner、KV 写入与采样检查。Graph 测试覆盖 eager 对照、
batch padding、变长 context 和跨 block 生成。

实现入口为 `microinfer/runner.py` 的 `_forward_for`、`capture_cuda_graphs`、
`_capture_bucket` 和 `_run_decode`；算子编译位于 `microinfer/layer/`。
测量与 trace 导出见 [基准测试](benchmarks.md)。
