# Capacity analysis

The method:
1. Work out each resource's ceiling: count / time held per request.
2. The lowest ceiling is the bottleneck.
3. Compare it with the load to get utilization.
4. Fix it, then recalculate, because the bottleneck moves.
5. Load test, and stop where P99 crosses the target. That is the usable capacity.

This is the paper version (steps 1-3), done on 2026-12-26. The step load test that checks it comes next. Every resource is counted per question asked to the app (one `POST /api/ask`).

## What one question uses

From the 8 questions logged so far (`data/logs/app-requests.jsonl` and `data/spend.jsonl`, run `app`):

| resource | per question |
|---|---:|
| Anthropic calls | 3.6 (S2, answer, about 1.6 quote calls) |
| Anthropic input tokens | 22,400 |
| Anthropic output tokens | 2,240 |
| Voyage rerank tokens | 49,500 (100 chunks with headers) |
| Voyage embed tokens | 44 |
| OpenSearch searches | 2, about 0.65 s together (client time, so an upper bound) |
| time from request to `done` | 13.7 s mean |
| quote threads | about 1.6 calls × 3.6 s ≈ 5.8 thread-seconds |

## The ceilings

Limits were read on 2026-12-26:
- **Anthropic:** from the `anthropic-ratelimit-*` response headers of a 16-token call costing $0.000003.
- **Voyage:** from https://docs.voyageai.com/docs/rate-limits. These are Tier 1 limits, which assumes our account is Tier 1 (a payment method added, under $100 paid).
- **Server threads:** from the running code.

| resource | count | held per question | ceiling, questions/s |
|---|---|---|---:|
| **Voyage rerank tokens per minute** | **4M TPM** | **49,500 tokens** | **1.35** |
| server threads (anyio default) | 40 | 13.7 s | 2.9 |
| quote thread pool | 16 | 5.8 s | 2.8 |
| Anthropic input tokens per minute | 10M ITPM | 22,400 | 7.4 |
| Anthropic output tokens per minute | 2M OTPM | 2,240 | 14.9 |
| OpenSearch search threads (12 cores) | 19 | 0.65 s | 29 |
| Voyage requests per minute (rerank, embed) | 2,000 RPM each | 1 each | 33 |
| Anthropic requests per minute | 13,000 RPM | 3.6 | 60 |

**Bottleneck: the Voyage reranker's tokens per minute,** at about 1.35 questions per second, or 81 per minute.

By Little's law, that rate is reached at about 1.35 × 13.7 ≈ 18 users each asking non-stop. Before the limit is reached, the reranker answers 429. Our client then waits 1, 2, 4 s and retries, so saturation shows up first as a rising P99, and only later as errors.

**Budget ceilings for testing** (totals, not rates):
- Voyage rerank: 115M free tokens left, about 2,300 questions.
- Anthropic: about $14.6 left, at $0.0034 a question about 4,300 questions.

## Utilization

| users asking non-stop | questions/s (users / 13.7 s) | rerank | server threads | quote pool |
|---:|---:|---:|---:|---:|
| 1 | 0.07 | 5% | 3% | 3% |
| 4 | 0.29 | 22% | 10% | 10% |
| 12 | 0.88 | 65% | 30% | 31% |
| 18 | 1.31 | 97% | 45% | 47% |

## If the bottleneck is fixed, where it moves

- **Rerank 50 chunks instead of 100.** Rerank tokens halve, and the rerank ceiling rises to about 2.7 questions per second. The thread pools (2.8-2.9) then become the bottleneck. Recall must be measured again (D25).
- **Voyage Tier 2** ($100 paid) doubles the token limit, with the same effect on where the bottleneck moves.
- **S2 run in parallel with the answer.** Time held per question drops, which raises the thread ceilings. The tokens per question do not change, so the reranker ceiling stays.
- **After those:** the next limit is Anthropic input tokens at 7.4 questions per second.

## What this does not cover yet

- **CPU** for fusion, header building and JSON. It is not measured; the load test shows whether it matters.
- **Short bursts.** Token limits are refilled continuously, so bursts can be refused before the per-minute average reaches the limit.
- **The deployed host.** The outside API ceilings travel with us. The thread pools and OpenSearch numbers must be worked out again on the host's cores and memory.
