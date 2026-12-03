# 调度与服务

MicroInfer 通过 decode 优先调度、分块 prefill 和 LRU 前缀缓存管理请求，
以 AsyncEngine 提供流式输出，并通过 FastAPI 暴露 OpenAI 兼容端点。

## 调度

`Scheduler.schedule()` 按以下顺序分配单步 token budget：

1. 为 running 请求安排 decode token。
2. 用剩余预算安排 waiting 请求的 prefill。
3. 两类请求同时出现时，形成 mixed step。

running 请求按 round-robin 轮转。`max_num_prefill_tokens` 限制单步 prefill
工作量，默认 512；较小的 chunk 缩短 decode 的等待间隔，同时增加完成 prefill
所需的 step 数。`mixed_batch=False` 选择 prefill-first，供策略对照使用。

`LLMEngine` 将 mixed step 拆为 decode、prefill 两次 Runner 调用，再按调度顺序
合并 token。decode 使用 CUDA Graph / compile，prefill 使用变长 Attention。

KV 不足时抢占 running 队尾并释放缓存，保留 token 历史以供重算。
`Scheduler.stats()` 提供 waiting/running 数量、各类 step 数及抢占次数。

## LRU 前缀缓存

`BlockManager` 用完整块 hash 识别可复用前缀，以引用计数管理共享物理块。

- 空闲块以 `(last_used, block_id)` 进入 lazy LRU heap，分配时跳过过期条目。
- 命中前缀时更新 recency；优先复用最久未使用的空闲块。
- `block_id_to_hashes` 记录反向映射，复用块时只删除该块对应的 hash。
- `BlockManager.stats()` 暴露命中 token、命中 block、淘汰与使用率。

## AsyncEngine

```text
asyncio event loop
  add_request / abort ── lock ──> scheduler
  step task           ── lock ──> asyncio.to_thread(engine.step_events)
  per-request queue   <────────── StreamEvent
```

一个后台 step task 串行执行模型；`asyncio.to_thread` 将同步计算移出事件循环。
每个请求有独立的 `asyncio.Queue`，idle 时通过 `asyncio.Event` 等待新请求。

`IncrementalDetokenizer` 对累计 token 解码，只发送稳定的新增文本，并暂存尚未
完整的 UTF-8 字符。消费者通过 `stream()` 接收增量事件。

`abort(seq_id)` 释放 KV 并发送终止事件。`max_waiting` 限制 active + queued
请求数，超过容量返回 `BackpressureError`；HTTP 映射为 429。
流消费结束后 `release` 清理请求状态，`stream()` 自动完成释放。

## HTTP API

```bash
python -m pip install -e '.[hf,serve]'
python -m microinfer.serve --model models/Qwen3-0.6B \
  --block-size 16 --num-blocks 1024 --compile-ops --use-cuda-graph
```

| 端点 | 内容 |
| --- | --- |
| `GET /health` | 引擎状态、队列长度、KV 使用率与 last_error |
| `GET /metrics` | Prometheus text 指标 |
| `GET /v1/models` | 已加载模型 |
| `POST /v1/completions` | 文本 / token prompt，batch 与 SSE |
| `POST /v1/chat/completions` | tokenizer chat template 与 SSE |

生成参数包括 `max_tokens`、`temperature`、`stream`、`stop` 和 `ignore_eos`；
HTTP 的 `temperature=0` 对应贪心生成。`stop` buffer 暂存可能匹配停止串的尾部，
命中后截断文本并返回 `finish_reason="stop"`。

```bash
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":16,"temperature":0,"stream":true}'
```

## 指标与验证

`/metrics` 输出请求计数、TTFT/TPOT histogram、running/waiting、KV 使用率、
前缀命中与淘汰、抢占以及 step 计数；投机模式还包含 draft 数与接受率。
指标保存在进程内，可由 Prometheus 抓取。

| 文件 | 覆盖 |
| --- | --- |
| `tests/components/test_scheduler.py` | 混合调度、轮转、chunk 上限与抢占 |
| `tests/engine/test_blockmanager.py` | LRU、引用计数与前缀复用 |
| `tests/components/test_async_engine.py` | 流式、取消、背压与 detokenizer |
| `tests/integration/test_mixed_batch.py` | 混合 step 与独立执行的 token 对照 |
| `tests/integration/test_serve.py` | HTTP、SSE、stop buffer 与 metrics |

`bench.online` 直接驱动 AsyncEngine，测量并发和晚到请求；命令见
[基准测试](benchmarks.md)。
