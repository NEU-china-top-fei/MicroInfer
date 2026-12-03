# 投机解码

MicroInfer 支持 greedy 投机解码。proposer 提议多个 draft token，target model
用一次 packed forward 验证并提交接受前缀，再通过普通 decode 生成下一个 token。
使用 `--use-speculative` 开启。

## Proposer

| 实现 | 候选来源 | 缓存与执行 |
| --- | --- | --- |
| `NgramSpeculator` | prompt 与已生成 token 中的重复 n-gram | 反向扫描 token 历史 |
| `DraftModelSpeculator` | 独立 HF causal LM | 每请求增量 KV |
| `NativeDraftSpeculator` | Qwen 模型，可按层裁剪 | MicroInfer paged KV、批量提议与 CUDA Graph |

默认 n-gram 长度为 3，最多提议 8 个 token。查找时跳过当前 occurrence，取历史
匹配位置之后的 continuation。复制、模板和重复文本可提供较多候选。
`--draft-model` 指定独立模型，`--draft-layers` 选择 native draft 的层数。

## 调度与验证

投机 step 在 waiting 队列为空、所有 running 请求为 greedy、每个请求都有 draft
且 KV 容量充足时执行；其他情况由普通调度器处理。

`Runner.run_verify` 将 `[last_token] + drafts` 作为 packed prefill，context
包含已有前缀，并返回所有 query 的 logits。target 的 argmax 和
`speculative_min_margin` 决定最长接受前缀；默认 margin 为 0.5，用于筛除 top-1
和 top-2 接近的候选。

接受的 draft 直接提交，随后普通 decode 生成 correction / next token。
verify 与 decode 使用不同的数值路径，BF16 下接近并列的 logits 可能产生 token
差异，margin 用于降低这种情况的发生率。

## KV 提交与回收

设验证前 token 长度为 `base`，接受 draft 数量为 `count`：

1. 临时追加 draft，并为验证分配 KV slots。
2. 验证后保留 `token_ids[:base + count]`，发布已接受完整块的 hash。
3. 设置 `num_cached_tokens = base + count - 1`，最后一个接受 token 交由普通
   decode 重算并生成下一 token。
4. `BlockManager.trim` 回收多分配的 block；拒绝部分的 KV 在后续写入时覆盖。
5. 达到输出长度或 EOS 时结束请求。

每次投机包含 draft 提议、target 验证和普通 decode；收益取决于接受率及 draft
成本。`bench.speculative` 和 `bench.draft_model` 同时记录吞吐、接受率与输出对照。

## 使用

```bash
# n-gram
python -m microinfer --model models/Qwen3-0.6B \
  --prompt 'Repeat exactly: The quick brown fox jumps over the lazy dog.' \
  --max-tokens 32 --greedy --block-size 16 --num-blocks 1024 --use-speculative

# native draft
python -m microinfer --model models/Qwen3-1.7B \
  --draft-model models/Qwen3-0.6B --draft-layers 28 \
  --prompt 'Hello' --max-tokens 32 --greedy --use-speculative \
  --compile-ops --use-cuda-graph

# n-gram 对照
python -m bench.speculative --model models/Qwen3-0.6B \
  --max-tokens 32 --runs 3 --block-size 16 --num-blocks 1024 --use-cuda-graph

# draft model 对照
python -m bench.draft_model --model models/Qwen3-1.7B \
  --draft-model models/Qwen3-0.6B --draft-layers 28 \
  --draft-num-blocks 512 --max-num-seqs 4 --max-drafts 4 \
  --output-len 32 --block-size 16 --num-blocks 512 --use-cuda-graph
```

## 代码与测试

| 文件 | 内容 |
| --- | --- |
| `microinfer/engine/speculative.py` | n-gram 与 HF proposer |
| `microinfer/engine/native_draft.py` | native paged / Graph proposer |
| `microinfer/model/draft.py` | 裁剪层的权重加载 |
| `microinfer/engine/llm_engine.py` | 验证、接受与回滚 |
| `microinfer/engine/scheduler.py` | draft 提交与状态推进 |
| `microinfer/engine/blockmanager.py` | 临时块回收 |

测试覆盖 n-gram 查找、greedy 输出对照、非 greedy 调度、接受前缀与 KV trim。
服务指标包含 `microinfer_spec_steps`、`microinfer_spec_draft_tokens`、
`microinfer_spec_accepted_tokens` 和 `microinfer_spec_acceptance_rate`。
