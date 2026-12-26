# Capacity analysis

The method:
1. Work out each resource's ceiling: count / time held per request.
2. The lowest ceiling is the bottleneck.
3. Compare it with the load to get utilization.
4. Fix it, then recalculate, because the bottleneck moves.
5. Load test, and stop where P99 crosses the target. That is the usable capacity.

Steps 1-3 were done on paper on 2026-12-26. The step load test (step 5) ran the same day; its result is at the end and in EVALS.md E31. Every resource is counted per question asked to the app (one `POST /api/ask`).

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

## Step 5: the load test (E31)

**Usable capacity on the laptop: 8 users at once, 0.69 questions per second.** The test stopped at 12 users (0.95 questions per second), where the ttft P99 was 14.0 s against the 12 s target.

**The paper analysis was right about throughput and wrong about what limits us.**
- No ceiling was reached. There were 0 retries, so no 429 came from Voyage or Anthropic, and the P50 stayed flat.
- The limit is the latency tail of the two Anthropic calls before the first token (S2 and the answer). It sits close to 12 s even at 2 users (P99 11.8 s).

So the next fix is cutting time held per question, which is Gate G. Once the tail is under the target, the throughput ceilings in the table above come back into play, starting with rerank tokens at 1.35 per second.

## After the fix: A3 (E32, D30)

S2 and both answers now start together, which takes S2 off the wait for the first token (step 4: fix, then recalculate).

**The test was run again, and every step to 24 users passed:**
- ttft P99 7.7-9.9 s;
- 2.56 questions per second, 3.7× before;
- 0 retries.

**The bottleneck moved, as the table predicted, to the quote pool (16 threads, about 2.8 per second).** Quotes P95 rose from 5.9 to 10.0 s and end to end P99 from 15.7 to 24.4 s. This happens after the answer, so the first token is not affected.

**The reranker was not a limit:** about 7.6M tokens per minute went through with no 429s, so our Voyage limit is above the Tier 1 figure assumed here.

**Next ceilings:**
- The quote pool. A bigger pool is free; the next limit after it is Anthropic's input tokens.
- The call pool: 64 threads at 3 calls per question, about 21 questions in flight.

## Our own limit, with the paid APIs faked (E33)

With Voyage and Anthropic replaced by stand-ins that wait as long as the real calls did ($0), throughput stops at **about 3.1 questions per second** from 32 users up to 96. The first token stays at P99 8.4-10.2 s, while end to end P99 grows from 18 to 44 s.

- **The bottleneck is the server's 40 threads, held per event, not per request.** A sync generator gets one thread turn per event, and an answer is about 90 events. Once threads are held by requests waiting on S2 or on quotes, every text event waits for one, so the stream slows after the first token.
- **The quote pool (16 threads) is next.**
- **The closed-loop test hides this from the ttft rule,** so the limit is read from the throughput plateau.

## After the async rewrite (E34, D31)

The request path is now async, so a waiting request holds no thread. With the paid APIs faked, throughput grew in step with users up to **16.3 questions per second at 160 users**. The first token P99 held at 9.0-9.6 s and end to end P99 at 18-21 s. Our server's own limit is above that.

**The next limit to show is OpenSearch** (BM25 P99 0.3 → 2.1 s from 24 to 160 users). It runs in Docker on the same laptop as the server and the load generator.

**With the real APIs, the order of limits is:**
1. Voyage rerank (the tier is unknown; at least 2.56 per second measured);
2. Anthropic input tokens (about 5.4 per second);
3. Anthropic output tokens (about 11 per second);
4. our server (above 16 per second).

**For 10,000 users asking 10 questions a day** (a peak of about 10 per second, if spread over 8 hours with a 2-3× peak):
- the server needs one instance, plus one for redundancy;
- the paid limits need about 2× Anthropic's input-token limit and about 30M rerank tokens per minute, or fewer chunks reranked, or a cache;
- the cost is about $0.005 per question, about $520 a day.

## Real Anthropic under load (E35)

With only the reranker faked, the real app reached 7.53 questions per second at 64 users with 0 retries. At 48 users it matched the fakes (4.90 against 4.72 per second). The real SDK and the real token streams add no visible cost at that rate.

The per-minute input-token limit (10M) did not trip, because the steps were 30 s long: the limit is a bucket refilled continuously, and a short burst fits in it. Sustained, the ceiling stays about 10M / 32.2K tokens / 60 ≈ **5.2 questions per second**.

### What the fakes copy, and what they leave out

**Copied:**
- the time of each call, drawn from about 1,400 recorded requests;
- the stream's shape: a wait for the first text, then pieces spread over the rest;
- the routing mix (14% candidates);
- about 1.6 quote calls per question;
- the reply formats;
- cancellation.

OpenSearch is real.

**Left out:**
- rate limits and slowing under load;
- the correlation between stages (a long question is slow everywhere);
- the real number and rhythm of token events (fakes send fewer, evenly spaced);
- the SDK's parsing and TLS cost;
- quote calls are given the whole quote stage's time, which is pessimistic.

E35 checked these against the real Anthropic API up to 7.5 questions per second, and the numbers held.
