# Attention

Attention 接收 Q/K/V 和每步 `AttentionMetadata`。`CachedAttention` 先写入本层
KV，再根据请求布局、设备和数据类型选择后端。

## 后端选择

| 场景 | 执行路径 |
| --- | --- |
| 无前缀 prefill | FlashAttention varlen；其他输入使用 GQA SDPA |
| 分页 decode，block size 为 256 的倍数且满足 FlashAttention 条件 | FlashAttention KV-cache kernel |
| 分页 decode，block size 和 head dimension 为 2 的幂 | Triton paged decode |
| 分页 prefill，满足 FlashAttention 分页条件 | 带 block table 的 varlen kernel |
| 其他分页 prefill，已有前缀占主导 | Triton paged prefill |
| 其他分页 prefill，query 与 context 长度接近 | gather KV + FlashAttention varlen |
| CPU 或其他布局 | PyTorch 参考实现 |

FlashAttention 路径使用 CUDA FP16/BF16，head dimension 不超过 256 且为 8 的倍数。
Triton decode 支持 FP32/FP16/BF16；Triton prefill 使用 FP16/BF16，head dimension
为 16 的倍数。具体分派位于 `microinfer/layer/paged_attention.py`。

## Paged decode

`triton_paged_decode` 的 query 形状为 `[requests, Hq, D]`，KV 形状为
`[blocks, block_size, Hkv, D]`。每个 program 负责一个 `(request, query head)`，
按 GQA 比例映射到 KV head，并分块扫描该请求的有效 context。

逻辑 token 位置 `t` 对应：

```text
physical_block = block_tables[request, t // block_size]
block_offset   = t % block_size
```

kernel 直接从分页存储读取 K/V，使用 online softmax 维护最大值 `m`、归一化和 `l`
以及加权累加值 `acc`。QK、softmax 状态与累加使用 FP32，最后将 `acc / l`
转换为输出 dtype。

### Split-K

当 `num_requests * num_query_heads < 64` 时，decode 使用 4 个 split：

- 每个 split 以交错 tile 扫描一部分 context；
- 第一遍写出局部 `(m, l, acc)`；
- reduce kernel 以全局最大值重新缩放局部状态，再合并输出。

并行度达到阈值时使用单 split，直接写入结果。split 数是 launch 常量，context
length 是 device 数据，因此同一 CUDA Graph 可重放不同有效上下文长度。

## Paged prefill

`triton_paged_prefill` 的 grid 为 `(ceil(max_q_len / 16), Hq, requests)`，
query tile 为 16，KV tile 为 32。kernel 通过 block table 读取缓存，用 `tl.dot`
计算 QK/PV，并在 FP32 中维护 softmax 状态。

causal mask 使用绝对位置 `prefix_len + query_row`，其中
`prefix_len = context_len - query_len`。每个请求的 context length 由
`cu_seqlens_k` 的相邻差分得到。

在未选中 FlashAttention 分页后端时，若
`sum(context_lens) >= 4 * sum(query_lens)`，优先选择 Triton paged prefill，
减少前缀 KV 的 gather 拷贝。其他输入使用 gather + varlen FlashAttention。
无前缀 prefill 直接使用当前 K/V。

## KV 写入与数值

`CachedAttention` 持有单层 `LayerKVCache`，通过 metadata 的 slot 索引写入缓存。
CUDA scatter kernel 和 Attention kernel 在同一执行流中按顺序运行。
GQA 按 head 映射访问 KV，避免展开 KV heads。

PyTorch 分页参考实现对 FP16/BF16 输入使用 FP32 计算 QK、softmax 和 PV，再转换
回输入 dtype。参考路径用于 CPU 执行和数值对照。

## 代码与测试

| 文件 | 内容 |
| --- | --- |
| `microinfer/layer/cached_attention.py` | 单层缓存写入与无前缀 prefill |
| `microinfer/layer/paged_attention.py` | 后端分派、gather 与参考实现 |
| `microinfer/layer/triton_paged_attention.py` | paged decode、split-K reduce、paged prefill |
| `microinfer/layer/metadata.py` | 请求长度、block table 与 slot 索引 |
| `microinfer/worker/triton_kv_store.py` | KV scatter |
| `tests/layers/test_triton_paged_attention.py` | 数据类型、乱序物理块、跨块长度、split-K 与 prefill 数值对照 |

```bash
python -m pytest tests/layers/test_triton_paged_attention.py -q
python -m pytest tests/integration -q
```

执行配置见 [torch.compile 与 CUDA Graph](compile-and-cuda-graph.md)，性能见
[基准测试](benchmarks.md)。
