# 架构

MicroInfer 是单进程、CPU / 单卡 CUDA 的 Qwen3 推理引擎。请求管理、模型执行和
KV 张量存储分别由 Scheduler、ModelRunner 和 KVCache 负责；同步生成与异步服务
共享同一个 LLMEngine。

## 生成流程

```text
LLM.generate
  → InputProcessor → Sequence → Scheduler.add
  → LLMEngine.step / step_events
      → Scheduler.schedule
      → ModelRunner.run（混合 step 分别执行 decode 和 prefill）
      → Scheduler.postprocess
  → OutputProcessor → 按输入顺序返回 text / token_ids
```

`LLM.from_pretrained` 加载本地配置、safetensors 和 tokenizer；`LLM.from_model`
接收已构造的模型和 tokenizer。`AsyncEngine` 在此基础上提供请求队列、流式事件与取消。

## 模块边界

| 模块 | 职责 |
| --- | --- |
| Sequence | token 历史、已计算长度、采样参数、请求状态与结束原因 |
| Scheduler | decode 优先调度、chunked prefill、round-robin 与抢占重算 |
| BlockManager | 物理块分配、引用计数、前缀 hash 与 LRU 淘汰 |
| KVCache / LayerKVCache | 全局张量分配与单层零拷贝视图 |
| AttentionMetadata | 每步的位置、slot、请求长度和 block table |
| CachedAttention | 写入本层缓存并选择 Attention 后端 |
| QwenModel | embedding、decoder layers、final norm 和 LM head |
| ModelRunner | 输入准备、缓存绑定、模型执行与采样 |
| LLMEngine | 调度、执行、状态提交和投机验证 |
| LLM / processors | 同步生成、tokenizer 接入与输出顺序 |
| AsyncEngine / detokenizer | 异步准入、增量文本、取消与背压 |
| serve | OpenAI 兼容 HTTP/SSE 与 Prometheus 指标 |

## 请求与缓存生命周期

Scheduler 先分配 decode token，再用剩余预算安排 prefill；单步 prefill 受
`max_num_prefill_tokens` 限制。混合 step 分两次调用 Runner，使 decode 保持
CUDA Graph / compile 执行路径。

模型执行完成后，Scheduler 更新已计算长度、发布完整块 hash，并提交生成 token。
未完成 prompt 的 chunk 只推进缓存。EOS、生成长度或上下文容量决定请求结束。
单请求长度上限为 `min(engine.max_model_len, num_blocks * block_size)`。

物理块通过引用计数支持前缀共享；引用归零的块进入 LRU 空闲池。decode 缺块时，
调度器抢占 running 队尾，释放 KV 并保留 token 历史，之后通过 prefill 重算。
取消或执行失败时释放请求的缓存引用。

调度细节、缓存指标与异步执行见 [调度与服务](serving.md)。

## KV 存储与元数据

Runner 持有 `KVCache.keys/values: [layers, blocks, block_size, Hkv, D]`。
`cache.layer(i)` 返回 `[blocks, block_size, Hkv, D]` 的零拷贝视图，绑定到对应层的
`CachedAttention`。模型前向接收每步 metadata，Attention 通过已绑定视图访问本层缓存。

`prepare_prefill/decode` 返回 `(input_ids, positions, metadata)`。同一个
`AttentionMetadata` 显式传递给模型各层，包含：

- token 位置与 `slot_mapping`；
- `cu_seqlens_q/k`、context lengths 和最大请求长度；
- 物理 block tables 与 direct-prefill 标记。

slot 的 block/offset 索引在层间复用。decode 使用 device metadata；prefill 和参考
后端所需的 CPU 长度信息按需转换并缓存。

`LayerKVCache.write_fast` 接收预计算索引，CUDA 上优先使用 Triton scatter。
`debug_mode=True` 启用 `write_checked` 的形状、范围与重复 slot 校验。
块释放后存储可复用，读取范围由 block table 和 context lengths 确定。

KV 池在模型 dtype/device 确定后分配，属于运行时状态。更换池时同步重建
BlockManager；所有请求共享的模型执行由引擎串行调度。

## 模型与权重

Qwen3 使用 GQA、逐 head Q/K RMSNorm、split-half RoPE 和 bias-free SwiGLU。
各层共享 `RotaryCache` 的 FP32 cos/sin 表，按 position 索引。

`load_model` 流式读取 safetensors，映射 Qwen3 参数名并支持 tied embeddings。
`QwenModel.fuse_weights()` 将 Q/K/V、gate/up 分别打包为一次 GEMM 的输入。
原始 Parameter 与 packed buffer 共享 storage，保留 checkpoint 参数名。
打包在最终 device/dtype 转换后执行，`--no-fuse-weights` 可关闭。

Attention 支持 dense `[batch, length, hidden]` 和 packed `[tokens, hidden]`：
dense 用于完整前向，packed 通过 metadata 读写 KV。普通 prefill 的 LM head
选择每个请求最后一个 query；投机验证返回所有 query 的 logits。

后端与融合细节见 [Attention](attention.md)、[执行优化](compile-and-cuda-graph.md)
和 [投机解码](speculative-decoding.md)。

## 验证与测量

组件测试覆盖缓存、调度、算子和 Runner；集成测试使用独立 Transformers Qwen3
随机 checkpoint 验证 dense、chunked prefill、decode、前缀复用和贪心生成。
测试 adapter 集中在 `tests/support/`。

`scripts/verify_checkpoint.py` 顺序加载真实模型并比较 logits 与生成 token。
`bench/` 提供离线吞吐、异步请求延迟及 profiling，详见
[测试指南](../tests/README.md) 和 [基准测试](benchmarks.md)。
