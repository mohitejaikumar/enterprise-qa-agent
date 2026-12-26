# Capacity and scale: what the system is tested to handle

**In short:**
- **Measured with the real APIs:** 7.53 questions per second (q/s) at 64 users with 0 errors and 0 retries, ttft P99 8.6 s. That was a 30 s burst, with real Anthropic and real Voyage embed and only the reranker faked (E35). Over full 120 s steps with every API real, 2.56 q/s at 24 users passed (E32). The limit was not reached in either run.
- **Measured with fakes:** our own server (one async uvicorn process) scaled linearly to **16.3 q/s at 160 users**. ttft P99 stayed at 9.3 s and its own limit was not found (E34).
- **Computed from limits on paper:** sustained, the first wall is **Anthropic input tokens at about 5.2 q/s**. The Voyage rerank tier is unknown: it is at least 2.56 q/s, which was measured.

Every number below is labelled **measured (real)**, **measured (fakes)** or **computed**. The method and the older paper ceilings are in [`capacity.md`](capacity.md). Latency questions (how stages are timed, P95 and P99, TTFT, streaming) are in [`interview-latency.md`](interview-latency.md), so they are not repeated here.

---

## 1. What we tested

Setup for every run:
- one 12-core laptop running the server, OpenSearch (Docker, 2 GB heap) and locust;
- a closed loop with a wait of 0, cycling the 300 dev questions (never the test split);
- a step **fails** if the client-side ttft P99 is over 12 s or more than 1% of requests fail.

The steps were 120 s each; E35 used 30 s steps.

| run | what changed | mode | max users (passed) | q/s | ttft P99 | total P99 | errors / retries | what limited it | cost |
|---|---|---|---:|---:|---:|---:|---|---|---|
| E31 | baseline: sync, S2 before the answer | real | 8 (stopped at 12) | 0.69 | 11.8 s (14.0 s at 12) | 20.1 s | 1 of 276 (`max_tokens`) / 0 | the latency tail of two serial Anthropic calls; nothing saturated | $0.90, $0.0033/q |
| E32 | A3: S2, the plain answer and the candidates answer start together (D30) | real | 24 (limit not found) | 2.56 | 7.7-9.9 s | 24.4 s | 2 of 1,159 (`max_tokens`) / 0 | the quote pool (16 threads), end to end only | $4.86, $0.0042/q |
| E33 | the paid APIs faked, still sync | fakes | 96 (all "passed") | ~3.1 plateau from 32 users | 10.2 s | 43.8 s | 0 / – | 40 threads, one thread hop per streamed event | $0 |
| E34 | async request path (D31) | fakes | 160 (limit not found) | 16.33 | 9.3 s | 19.1 s | 0 / – | not found; first sign: OpenSearch BM25 P99 0.3 → 2.1 s | $0 (+$0.0095 check) |
| E35 | async, real Anthropic + embed, fake rerank | real (rerank fake) | 64 (limit not found) | 7.53 | 8.6 s | 19.9 s | 0 / 0 | not reached; a 30 s burst fits Anthropic's token bucket | $2.06 (ledger), $0.0039/q |

**Little's law check** (in flight = throughput × time per request). Closed loop, so in flight = users:
- E34: 160 / 16.33 = 9.8 s per question;
- E35: 64 / 7.53 = 8.5 s; 48 / 4.90 = 9.8 s.

That matches the measured end-to-end times, so the q/s numbers are consistent with the latency numbers.

**Real against fakes (E35 vs E34, 48 users):** 4.90 against 4.72 q/s, and ttft P99 9.0 against 9.2 s. The fakes were faithful up to 7.5 q/s.

---

## 2. Ceilings of the current system (async + A3), lowest first

Per question, from E35's ledger window: 32.2K Anthropic input tokens, 2.0K output tokens and 4.6 calls (2,239 calls / 486 questions). From `capacity.md`: 49.5K Voyage rerank tokens.

| # | resource | limit | per question | ceiling, q/s | how we know |
|---|---|---|---|---:|---|
| 1 | Voyage rerank tokens/min | **tier unknown.** Tier 1 docs say 4M TPM, but we pushed more with 0 429s | 49.5K | **≥ 2.56** (2.56 × 49.5K × 60 ≈ 7.6M TPM, 0 retries) | measured (real), lower bound |
| 2 | Anthropic input tokens/min (ITPM) | 10M (response headers) | 32.2K | **10M / 32.2K / 60 ≈ 5.2** sustained; 7.53 for a 30 s burst | computed; burst measured (real) |
| 3 | our server (1 uvicorn process, 1 event loop) | not found | – | **≥ 16.3** | measured (fakes) |
| 4 | Anthropic output tokens/min (OTPM) | 2M | 2.0K | 2M / 2.0K / 60 ≈ **16.4** | computed |
| 5 | OpenSearch (Docker, same laptop) | 19 search threads | 2 searches, ~0.65 s | paper 29; at 16.3 the BM25 P99 grew 0.3 → 2.1 s | computed + measured (fakes) |
| 6 | Voyage requests/min | 2,000 RPM each for rerank and embed (Tier 1 docs) | 1 each | 2,000 / 60 ≈ 33 | computed |
| 7 | Anthropic requests/min | 13,000 RPM | 4.6 | 13,000 / 4.6 / 60 ≈ **47** | computed |

**Two notes on the Anthropic limits** (from the [rate-limits doc](https://platform.claude.com/docs/en/api/rate-limits)):
- Our limits (10M / 2M / 13,000) match the **Scale tier** row for Haiku 5.5. Scale is the highest standard tier, so more needs the Custom tier, through sales.
- The doc says the API "uses the token bucket algorithm ... capacity is continuously replenished up to your maximum limit". That is why E35's 30 s burst at 7.53 q/s passed. It also describes **ramp limits**: a sharp jump in usage can get 429s even while under ITPM/OTPM. Our E35 burst did not trigger one, but a real morning peak could.

**Why the burst passed (computed, assumption: the bucket holds one minute's worth, 10M):**
- 7.53 q/s needs 7.53 × 32.2K × 60 ≈ 14.5M tokens a minute, which is 4.5M a minute more than the refill.
- A full bucket would last about 10M / 4.5M ≈ 2 minutes. A 30 s step cannot show that.

---

## 3. Is it enough for 10,000 users × 10 questions a day?

### The load (assumptions labelled)

| step | arithmetic | result |
|---|---|---:|
| questions per day | 10,000 × 10 | 100,000 |
| **assumption:** spread over an 8-hour working day | 100,000 / (8 × 3,600) | **3.5 q/s average** |
| **assumption:** peak is 2-3× the average | 3.47 × 2 to 3.47 × 3 | **7-10 q/s peak** |
| design target | rounded up | **~10 q/s** |
| requests in flight at the peak (Little's law) | 10 q/s × 8.5-9.8 s (E35, E34) | **~85-100** |

If traffic were spread over 24 hours instead (a global company), the average would be 100,000 / 86,400 ≈ 1.2 q/s. The 8-hour case is the harder one, so we plan for it.

Note: 10,000 users are not 10,000 concurrent requests. A real user reads the answer and thinks before asking again. The load test's "users" have no think time, so each one is one request in flight.

### Need against limit at 10 q/s

| resource | need at 10 q/s | limit | enough? |
|---|---|---|---|
| our server | 10 q/s | ≥ 16.3 measured (fakes) | **yes**, one instance at ≤ 61% of what was proven |
| Anthropic ITPM | 10 × 32.2K × 60 = **19.3M/min** | 10M | **no**, 1.9× short. Even the 3.5 q/s average needs 6.7M (fits) |
| Anthropic OTPM | 10 × 2.0K × 60 = 1.2M/min | 2M | yes (60%) |
| Anthropic RPM | 10 × 4.6 × 60 = 2,760/min | 13,000 | yes (21%) |
| Voyage rerank TPM | 10 × 49.5K × 60 = **29.7M/min** | unknown, ≥ 7.6M proven | **unknown**, probably no |
| Voyage RPM | 600 rerank + 600 embed/min | 2,000 each (Tier 1) | yes |
| OpenSearch | 20 searches/s | paper 29; tail rising at 16 q/s on the laptop | probably yes on its own host; must be measured there |

### Verdict

- **Our server is enough.** One instance covers the peak. Run two for redundancy, so one can fail or be redeployed.
- **The paid API limits are not enough at the peak as configured.** Anthropic input tokens give about 5.2 q/s sustained against the ~10 q/s needed. The Voyage rerank tier is unknown and needs about 30M tokens a minute.
- **At the average (3.5 q/s), Anthropic fits** and Voyage is still unconfirmed. So the problem is the peak hours, not the daily volume.

### Fixes, with trade-offs

| fix | effect on the limit | trade-off |
|---|---|---|
| Ask Anthropic for a Custom tier / limit increase | the ceiling scales with the limit: 20M ITPM ≈ 10.4 q/s | no change in price per token; lead time is not ours to control |
| Drop the speculative candidates answer (D30 option A1: start only S2 + plain, start candidates only when S2 says so) | **estimate:** the extra answer added 30.9K − 22.3K ≈ 8.6K input tokens (E32 vs E31). A1 ≈ 22.3K + 0.14 × 8.6K ≈ 23.5K → 10M / 23.5K / 60 ≈ **7.1 q/s** | D30's simulation: ttft P99 11.5 s against A3's 9.2 s, close to the 12 s target |
| Prompt caching (cached reads do not count toward ITPM, per the doc) | could be large, but **not measured** | as built, each call has its own system prompt, so a question's calls share no prefix. The doc says "a cache entry becomes available only after the first response starts", so A3's three parallel calls cannot share it anyway. We would need to restructure the prompts and stagger the calls |
| Smaller context (5,000 → 2,000 tokens) | fewer input tokens per answer call; saving not measured | answer words found 0.914 → 0.886 (DECISIONS Minor, Phase 3) |
| Rerank 50 chunks instead of 100 | halves rerank tokens: ~14.9M TPM at 10 q/s | recall must be measured again (D25: the reranker's gain is mostly on reworded questions) |
| Confirm the Voyage tier; buy Tier 2 or higher | Tier 2 doubles Tier 1's TPM (`capacity.md`) | small cost; we do not know our current tier |
| Cache answers to repeated questions | removes all paid calls on a hit | hit rate unknown on enterprise questions; **the cache key must include the user's permission set** (plus the index version), or one user's answer leaks to another |
| Overflow to another model (e.g. Haiku 4.5 has its own row of limits) or another route to the same model | adds a second bucket | quality must be re-evaluated (E30's numbers are for Haiku 5.5); ramp limits mean shifting traffic gradually |
| Admission control: queue at the door when near the limit | turns 429 storms into a predictable wait | users wait at the peak; needs a shared counter if there are many instances |

### Cost (computed)

| item | figure | source |
|---|---:|---|
| Anthropic per question | $0.0042 | E32 (E35 measured $0.0039; we use the higher one) |
| Voyage rerank per question, after the free tokens | ~$0.001 | EVALS: "about $0.98 instead of $0.73 per 1,000 questions" with headers |
| Voyage embed | negligible (44 tokens per question) | `capacity.md`; not priced in the repo |
| **per question** | **≈ $0.0052** | |
| per day | 100,000 × $0.0052 ≈ **$520** | |
| per month (22 working days) | $520 × 22 ≈ **$11,400** | |
| per user per month | 10 × 22 × $0.0052 ≈ **$1.14** | |

A3 costs +29% per question (E31 $0.0033 → E32 $0.0042). At this volume that is about $0.0009 × 100,000 ≈ $90 a day for the faster first token. The Scale tier's monthly spend cap ($200,000, from the doc) is far above $11.4K.

### What is NOT yet known

- **Numbers on a real host.** Everything ran on one laptop with locust, the server and OpenSearch sharing 12 cores. The project is intentionally not deployed (D32), so a host's shared vCPUs and its network distance to the APIs are unmeasured.
- **The Voyage tier** and its real TPM limit.
- **Sustained 429 behaviour:** no run held more than 10M input tokens a minute for longer than 30 s. It needs 2-minute steps, at about $1.9 a minute (E35).
- **The real traffic shape:** the peak factor, think time, how often questions repeat, and how long answers are.
- **Our server's real ceiling:** above 16.3 q/s, not found. The memory per process was not measured either.
- **Ramp-limit behaviour** at a sudden morning peak.

---

## 4. Is the code single-threaded?

**Yes for our Python code, no for the system.**
- The app is **one uvicorn process with one asyncio event loop on one thread**. It runs many requests *concurrently* (it switches between them while each waits on the network), but not *in parallel*. Python's GIL lets only one thread run Python code at a time, but a thread waiting on a socket releases it, so I/O waits overlap with threads too. That is why the sync version reached 3.1 q/s with 40 threads: the limit was the number of threads, not the GIL. Async gets the same overlap with one thread and no per-thread cost.
- **OpenSearch is a separate, multi-threaded Java process.** The paid APIs run on other companies' machines.
- **Sync routes still use the threadpool.** `/api/doc`, `/api/examples`, `/api/health` and `/` are plain `def`, so FastAPI runs them on anyio's thread pool (40 threads). `/api/ask` is `async def`, so it uses no thread while it waits (D31).

**Why one thread is enough here:** the work is I/O-bound. A question spends about 8.5-9.8 s waiting on Voyage, OpenSearch and Anthropic, and very little time on our CPU:
- the RRF fusion of 2 × 300 ids;
- building headers for 100 chunks;
- cutting the context with the tokenizer;
- parsing JSON;
- sending about 90 events.

**An upper bound on our CPU time (computed):** at 16.3 q/s the loop was not saturated (throughput still grew linearly). So the loop-thread CPU per question is below 1 / 16.3 s ≈ **61 ms**.

**What would break it:** CPU-bound work on the loop, such as a local reranker, local embeddings or big JSON. While it runs, it blocks *every* request, because nothing else runs on that thread. Small blocking calls also sit on the loop today: the spend-ledger append, the request-log append, and `threading.Lock` in `Budget`. They are short and uncontended, but they are not free.

**How to use more cores and machines:**
1. `uvicorn --workers N` (or gunicorn with uvicorn workers): N processes, each with its own loop and its own GIL, sharing one listening socket.
2. Several instances behind a load balancer. Each request is self-contained, so no sticky sessions are needed.
3. CPU-heavy steps go to a process pool (or a separate service). That keeps them off the loop.

**Caveats when scaling out (from the code):**
- **Memory:** each process loads all 209,155 chunks and their headers. N workers means N copies (not measured).
- **Budget:** `Budget` reservations (the worst case of calls in flight) live in each process's memory. The ledger file is shared and append-only, and each process reads the others' lines. But it cannot see their *in-flight* reservations, so N processes can overshoot a cap by up to N − 1 processes' in-flight worst cases. Across machines, the file ledger does not work at all: it needs a shared store (Redis or Postgres).
- **Logs:** every process appends to the same request log and retry log. The lock in `_write` only works within one process. Production should log to stdout or to a log pipeline.
- **SSE behind a proxy:** the load balancer must not buffer the stream, and its idle timeout must be longer than the end-to-end P99 (~20 s).

---

## 5. Interview questions and model answers

### A. Capacity planning

**1. How many users can your system serve?**
It depends which limit you mean, so I give three numbers:
- With every API real, 2.56 questions a second passed at 24 users with 0 retries (E32). With real Anthropic, 7.53 a second held for a 30 s burst at 64 users (E35).
- Our own server scaled linearly to 16.3 a second with the paid APIs faked (E34).
- Sustained, Anthropic's 10M input tokens a minute caps us at about 10M / 32.2K / 60 ≈ 5.2 a second.

For 10,000 users asking 10 questions a day, that is enough on average (3.5 a second) but not at a peak of about 10.
*Be honest about:* all of it is on one laptop; the project was not deployed (D32), so no host was measured.

**2. Walk me through the capacity estimate for 10,000 users.**
- 10,000 × 10 = 100,000 questions a day. Over 8 working hours that is 3.5 a second; with a 2-3× peak, 7-10.
- By Little's law, 10 a second × about 9 s each ≈ 90 requests in flight. One instance has handled 160.
- Then I check each limit at 10 a second: Anthropic input 19.3M a minute against 10M (short), output 1.2M against 2M (fine), requests 2,760 against 13,000 (fine), Voyage rerank 29.7M against an unknown tier.

*Be honest about:* the 8-hour day and the 2-3× peak are assumptions, not measurements.

**3. What is Little's law, and how did you use it?**
Requests in flight = throughput × time each request spends in the system (L = λW).
- We used it to check the load tests: 160 users / 16.33 a second = 9.8 s, which is what the end-to-end time showed (E34).
- We used it to size the system: 10 a second at about 9 s means about 90 in flight.
- It also explains the sync plateau in E33: with throughput stuck at 3.1, each added user only made W bigger (end to end P99 18 → 44 s).

**4. What is the bottleneck now, and how did it move?**
- E31: the latency tail of S2 and the answer running one after the other. Nothing was saturated.
- A3 removed that, and the quote pool showed (E32).
- With the paid APIs faked, our 40-thread pool was next (E33). The async rewrite removed it, and OpenSearch's tail started to show (E34).
- With the real APIs, the order is Voyage's unknown rerank tier, then Anthropic input tokens at about 5.2 a second.

That is the method from `capacity.md`: fix the lowest ceiling, recalculate, and test again.

**5. How much will it cost at that scale?**
About $0.0042 for Anthropic plus about $0.001 for Voyage rerank after the free tokens, so about $0.0052 a question. That is about $520 a day, about $11,400 a month over 22 working days, and about $1.14 per user per month. A3 adds 29% to the Anthropic part, about $90 a day, to bring the first token P99 from 14.0 s to under 10 s.
*Be honest about:* a cancelled answer's cost is a lower bound (thinking tokens not yet counted are missed).

### B. Load-testing method

**6. Closed loop or open loop, and why does it matter?**
Ours is closed: each simulated user sends the next question only when the last one ends, with no wait. When the server slows down, users send less, so the load drops just when it should hurt. In E33 every step "passed" the ttft rule even though throughput was stuck at 3.1 a second and end to end doubled. An open-loop test sends at a fixed arrival rate whatever happens, which is closer to real users.
*Be honest about:* our numbers are "latency at N concurrent users", not "latency at X requests a second".

**7. What is coordinated omission? Did it bite you?**
It is when the load generator waits for slow responses, so it never sends the requests that would have measured the slowness. Yes: in E33 the thread-pool limit was hidden from the ttft rule, because users stuck in slow streams stopped sending. We caught it from the throughput plateau and the end-to-end P99 (18 → 44 s), not from the pass/fail rule. Since then we read throughput per step as well as the stop rule.

**8. Why step load, and how did you choose the stop rule?**
A step load raises users in fixed steps (1, 2, 4, 8, ... in E31; up to 160 in E34) and judges each step on the requests that finished in it. That shows where latency or errors break, not only one number. The owner set the rule: ttft P99 over 12 s or errors over 1%. The last passing step is the usable capacity. Locust's `StepLoad` shape stops the run after the first failing step, which also caps spend.

**9. Is a P99 over 100-200 requests meaningful?**
Only roughly. With 114 requests (E31's 12-user step), P99 is about the 2nd-slowest request. With 226 (E35's 64-user step), it is about the 2nd-3rd slowest. So the 11.8 → 14.0 s jump in E31 is partly noise. Longer steps or pooled runs would make it stable; E35's 30 s steps are the weakest.
*Be honest about:* we report n next to every percentile for this reason.

**10. Why fake the APIs, and how do you know the fakes are faithful?**
The real APIs would hide our own limit behind their rate limits and price; fakes found it for $0 (E33, E34).
- **What they copy:** each call's wait is drawn from about 1,400 recorded real requests, plus the stream's shape, the 14% candidates mix, about 1.6 quote calls and cancellation.
- **What they leave out:** rate limits, slowing under load, correlation between stages, and the real token rhythm.
- **The check:** E35 ran real Anthropic, and at 48 users got 4.90 against the fakes' 4.72 a second, with the same ttft P99.

This is service virtualization: it is valid for *our* capacity, not for theirs.

### C. Concurrency model

**11. Your code uses async/await. How could threads be the bottleneck?**
Before D31 the pipeline was a *sync* generator. FastAPI streams a sync generator by calling `iterate_in_threadpool`, which is one `anyio.to_thread.run_sync` per event, from a pool of 40 threads. An answer is about 90 events, and each one waited for a free thread. Many threads were held by requests blocked on S2 or on the quote pool. So the first token was fine, but the answer stage P50 went from 3.9 to 22 s, and throughput stayed at about 3.1 a second (E33). We did not pick the thread; the framework did. That is why it was invisible in our code.

**12. What exactly did the async rewrite change?**
- AsyncAnthropic, and httpx `AsyncClient` for both Voyage and OpenSearch's REST API.
- `async def ask`, and the A3 answers as asyncio tasks.

Now a request waiting on the network holds nothing; it is just a suspended coroutine on the event loop. A cancel closes the losing stream at once. Throughput went from 3.1 to 16.3 a second, and the answer P50 at 96 users went from 22.2 to 3.9 s (E34). The eval code keeps the blocking clients, so no evaluated number changed.
*Be honest about:* there are now two client paths to keep in step.

**13. Is it single-threaded? What about the GIL?**
Our Python code runs on one event-loop thread in one process: that is concurrency, not parallelism. The GIL means more threads would not run Python in parallel anyway. That is fine because the work is I/O-bound. At 16.3 a second the loop still had room, so our CPU per question is under about 61 ms. OpenSearch is its own multi-threaded process. To use more cores we run more processes (`--workers`), not more threads.

**14. What would you never put on the event loop?**
Anything CPU-heavy or blocking: a local cross-encoder, local embeddings, big JSON, a sync HTTP client, or `time.sleep`. While it runs, every other request stalls. Those go to a process pool or a separate service. The `Budget` lock and the log appends are blocking today, but they are microseconds and uncontended; I would move the logs to a queue if profiling showed them.

### D. Rate limits and retries

**15. How do Anthropic's rate limits work, and why did 7.53 q/s pass above a 5.2 q/s ceiling?**
They are input tokens, output tokens and requests per minute, enforced by a token bucket that "is continuously replenished up to your maximum limit". A bucket allows bursts. E35's 30 s steps at 7.53 a second used about 7M tokens, and the busiest minute was 8.67M against 10M. Sustained, 7.53 a second needs 14.5M a minute, so the bucket would drain in about 2 minutes (computed, assuming it holds one minute's worth). The doc also notes that cached input tokens do not count toward ITPM, and that sudden jumps can hit a separate ramp limit.

**16. How do you handle 429s and overloads?**
- **Anthropic:** the SDK's own retries are off (`max_retries=0`). The app retries rate-limit, overloaded and unavailable errors after 2, 10 and 30 s, and uses `retry-after` when it is longer (non-streaming calls). A streamed answer is retried only if no text has been sent yet, so the reader never sees text twice.
- **Voyage:** up to 10 attempts with waits of 1, 2, 4 ... capped at 60 s.
- Every retry is logged to `retries.jsonl`. It has 0 rows across all five runs.

*Be honest about:* there is no jitter, so many requests refused together retry together. Voyage's worst case is about 5 minutes of waits.

**17. Would you use hedged requests?**
For embed and rerank, yes, as an option: if a call is slower than its P95, send a second one and take the first answer. It cuts the tail for a few percent more calls. Embed varied from about 0.3 s P50 to 1.6-2.7 s P99 in E35. I would not hedge the Anthropic calls: they are the expensive ones and they hit the token limit first. Hedging also doubles load exactly when a provider is struggling, so it needs a cap.
*Be honest about:* it is not built.

### E. Speculative execution (A3)

**18. What is A3, and what does it cost?**
S2 (the sufficiency check), the plain answer and the candidates answer start at the same moment. Nothing is shown until S2 chooses, and the other answer is then cancelled. It took S2 off the wait for the first token: ttft P99 at 12 users went from 14.0 to 9.9 s, and throughput rose 3.7× (E31 → E32). It costs +29% per question ($0.0033 → $0.0042) and about 8.6K more input tokens. That lowers the Anthropic token ceiling, which is now our tightest. It never shows an answer S2 would not have chosen, which A2 would have done for about 10% of readers.

**19. Would you keep A3 at 10,000 users?**
Only if the token limit is raised. A3 trades tokens for latency, and tokens are now the scarce resource. With the current 10M limit, A1 (start the candidates answer only when S2 asks for it) gives an estimated 7.1 against 5.2 questions a second, for a ttft P99 near 11.5 s in D30's simulation instead of 9.2 s. That is a decision for the owner, with an eval run first.

### F. Scaling out and failure modes

**20. How would you scale to 10× (100 q/s) and 100× (1,000 q/s)?**
**At 10×:**
- several app instances behind a load balancer: 100 / 16.3 means at least 7 if the measured lower bound were the real limit, likely fewer;
- OpenSearch on its own cluster, with replicas for read throughput (the BM25 tail grew at 16 a second on a shared laptop);
- an Anthropic Custom tier: 100 × 32.2K × 60 ≈ 193M input tokens a minute;
- prompt caching and an answer cache;
- probably a self-hosted reranker, since 300M rerank tokens a minute is a lot to rent;
- a shared Budget and cache in Redis.

**At 100×:** several regions, more than one model provider route, and admission control.
*Be honest about:* none of this is tested; it is the plan the measured ceilings point to.

**21. What happens when Anthropic is slow or down?**
- The `sources` event goes out right after retrieval, so the user still sees the documents found. That is a useful fallback: search results without an answer.
- If S2 fails, the verdict becomes "unchecked" and the plain answer is used.
- If the answer fails after the retries, the stream sends an `error` event and then `done`.
- If quotes fail, the answer is already on screen; only the snippets are missing.
- The client timeout is 120 s per call.

*Be honest about:* there is no circuit breaker, no server-side deadline per request and no load shedding. A long outage means many requests sit in retries (2 + 10 + 30 s) before failing.

**22. What state stops you from just adding instances?**
- The request path is stateless: chunks and indexes are read-only, and each request is self-contained.
- The shared state is the spend ledger and Budget, the request and retry logs, and any future cache. Budget reservations are per process, so N processes can overshoot a cap a little. Across machines the file ledger must move to Redis or Postgres.
- A future answer cache must be shared and keyed on the question, the permission set and the index version.
- Memory: every process holds all 209,155 chunks.

**23. Latency, cost or quality: which did you trade, and where?**
- A3 traded cost (+29%) for latency (ttft P99 14.0 → 9.9 s) at the same quality.
- Reranking 50 chunks instead of 100 would trade quality (recall) for cost and Voyage capacity.
- A smaller context trades quality (answer words found 0.914 → 0.886 at 2,000 tokens) for tokens and speed.
- Caching trades freshness and permission risk for all three.

We put the three numbers side by side in each gate (D30) instead of optimising one.

---

## 6. Sources

- `EVALS.md`: E31, E32, E33, E34, E35 (load tests), and the rerank header cost (about $0.98 per 1,000 questions after the free tokens).
- `docs/capacity.md`: method, paper ceilings, the fakes' fidelity, and the 10,000-user estimate.
- `DECISIONS.md`: D30 (A3), D31 (async request path), Minor (context size against facts found).
- `docs/interview-latency.md`: latency measurement Q&A.
- Code:
  - `src/enterprise_qa/pipeline.py` (`Pipeline.ask`, `Speculative`, retries);
  - `src/enterprise_qa/server.py` (async `/api/ask`, sync routes);
  - `src/enterprise_qa/retrieve.py` (`AsyncRetriever`);
  - `src/enterprise_qa/fakes.py`;
  - `src/enterprise_qa/answering.py` (`Budget`, `RETRY_WAITS_S`, `TIMEOUT_S`);
  - `src/enterprise_qa/embed_eval.py` (`post_voyage` retries);
  - `src/enterprise_qa/spend.py` (`Ledger`);
  - `loadtest/locustfile.py` (`StepLoad`, stop rule).
- Data:
  - `data/spend.jsonl`: E31 22.3K, E32 30.9K and E35 32.2K input tokens per question; E35 busiest minute 8.67M; 157.5M of 190M free rerank tokens used;
  - `data/logs/app-requests.jsonl`;
  - `data/cache/metrics/ramp-*.json`.
- Anthropic rate limits (token bucket, Scale tier limits, cache-aware ITPM, ramp limits): https://platform.claude.com/docs/en/api/rate-limits
- Anthropic prompt caching ("a cache entry becomes available only after the first response starts"): https://platform.claude.com/docs/en/build-with-claude/prompt-caching
