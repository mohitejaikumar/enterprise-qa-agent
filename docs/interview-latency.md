# Latency interview answers

Model answers to the latency questions an interviewer is likely to ask about this app. Say them in your own words; the numbers are what make them credible.

The numbers so far come from smoke runs: 3 dev questions one at a time (tag `smoke2`), plus single requests checked by hand. A P95 over 3 requests means little. The Phase 4 load test will replace these numbers, and this file will be updated then.

Code: the stage timers are in `src/enterprise_qa/retrieve.py` (`Retriever.search`) and `src/enterprise_qa/pipeline.py` (`Pipeline.ask`, `_answer`). The percentiles are in `src/enterprise_qa/latency.py`, and the load test is `loadtest/locustfile.py`.

## A. How we measured

### 1. How did you measure the latency of each stage?

**Answer.** We time it inside the server with `time.perf_counter()`. That is a monotonic clock, so a system clock change (NTP) can't make a stage look shorter or negative. The work is timed in two places:
- The retriever times its steps one after another: embed, bm25, knn, rerank. Their sum is `retrieve`.
- The pipeline times `context`, `s2`, `answer` and `quotes`.

Three milestones are also recorded, each counted from the moment the request arrives: first token (`ttft`), answer ready, and end to end. All of them go into the final `done` event and into one JSON row per request in `data/logs/app-requests.jsonl`. `latency.py` reads those rows and computes the percentiles.

**Proof that nothing is missed.** In one logged request, embed 1047 + bm25 204 + knn 416 + rerank 2373 = 4040 ms, against `retrieve` 4041. Then retrieve 4041 + context 1 + s2 2046 + answer 2764 + quotes 2247 = 11,099 ms, against a total of 11,102. The 3 ms left over is the time spent sending events.

### 2. Do the stages overlap? Can I add them up?

**Answer.** The stages run one after another, so adding the top-level ones is fine. There are two traps:
- `retrieve` is the parent of embed, bm25, knn and rerank. Count either the parent or its four children, never both.
- First token, answer ready and end to end are milestones, not stages. First token = retrieve + context + s2 + the model's time to its first token. In the row above, 4041 + 1 + 2046 = 6088 ms, and the first token came at 7674 ms, so the model took about 1.6 s to start. That 1.6 s is also inside the `answer` stage (2764 ms).

### 3. How do you compute P95 and P99?

**Answer.** Sort the values and interpolate linearly between the two nearest ones. This is the same method as numpy's default. With 100 requests:
- P95 sits at position 99 × 0.95 = 94.05, between the 95th and 96th sorted values.
- P99 sits at position 98.01, which is almost exactly the second-slowest request.

So with 100 requests, P99 is set by one or two requests. We report n next to every percentile. A stable P99 needs thousands of requests, or several runs pooled together.

**Follow-up traps.**
- **Can you add the P50s of the stages to get the P50 end to end?** No. Each stage's median comes from a different request. In the smoke run the stage P50s add up to 2.8 + 3.6 + 3.2 + 2.2 = 11.8 s, while the end-to-end P50 is 11.1 s. That is why we time end to end directly.
- **Can you average the P95s of two runs?** No. Pool the raw times (or the histograms) and compute the percentile again.

### 4. Why report P95 and P99, not the mean?

**Answer.** Latency is skewed to the right: most requests are fine, and a few are very slow. The mean hides those few. In our smoke run, quotes had a P50 of 2.2 s and a P95 of 4.8 s.

P99 also matters more than it sounds. Take a user who asks 20 questions a day. The chance that at least one of them is at P99 or slower is 1 − 0.99²⁰ ≈ 18%. So "1 in 100" ends up hitting about one user in five, every day.

### 5. What exactly is your time to first token (TTFT)?

**Answer.** It is the time from the request arriving at the server to the first answer token being sent to the client. It is not the time to the first byte. The `sources` event goes out earlier, right after retrieval (about 2.8 s), so the user already sees which documents were found.

One detail: we hold back text only while the reply could still turn out to be the abstention string `ANSWER_NOT_IN_CONTEXT`. That is the first few characters, and it is part of TTFT.

The model's own share (about 1.6 s in the example) covers the network round trip, reading the roughly 5,000-token context (prefill) and its adaptive thinking at low effort, all before the first text token.

**Be honest about.** This is the server's view. The browser sees it plus the network.

### 6. Why measure on both the server and the client?

**Answer.** The server's numbers show where the time goes. The client's numbers show what the user feels: network, TLS, and waiting in the server's queue before work starts. The gap between the two is queueing plus network. Locally that gap is close to zero; once deployed, it matters. The locust load test measures TTFT and total on the client side, from the streamed events, so we get both.

### 7. How did you handle warm-up and cold start?

**Answer.** At startup, `Pipeline.load()` runs one search ("warm up") and loads the tokenizer, so the first real user doesn't pay for opening connections and loading files.

A host that scales to zero would add a cold start on top: starting the process and loading 209K chunks. We'd measure that separately and report it as its own number, or keep one instance always running. Mixing it into P99 would hide it.

### 8. How did you load test? What is wrong with it?

**Answer.** We use locust with N simulated users. Each user sends the next dev question as soon as the previous answer ends (wait 0), going through 100 dev questions in a fixed order, and never the test split. We run at 1 user and at 4 users: the difference between the two shows how much time is spent waiting on shared resources.

**What's wrong with it: coordinated omission.** This is a *closed-loop* test, where a user waits for its answer before sending again. When the server slows down, users send less, so the load drops exactly when it should hurt, and the tail looks better than it is. An *open-loop* test sends at a fixed rate whatever happens. For example, k6's arrival-rate executors work this way.

Our per-request server times are still correct for the requests that were sent. But the result must be stated as "latency at 4 concurrent users", not "latency at X requests per second".

### 9. Failed requests: are they in the percentiles?

**Answer.** They are counted but not timed. A request that fails fast would make the P50 look better, and a timeout would make it look worse; neither tells you how long an answer takes. So we report the error rate next to the percentiles.

**Be honest about.** If the error rate is high, percentiles over the successes alone flatter the system. You must read the two together.

### 10. Did measuring latency find any bugs?

**Answer.** Two. We found them by checking that the stages add up to the total.
- **Tokenizer.** The first smoke run had a TTFT of 11.8 s, and about 2 s of it belonged to no stage. That gap was in context building: the tokenizer was loaded again for every question. Loading it once (with `@cache`, warmed at startup) cut context building from about 2 s to 2 ms.
- **Spend ledger.** Each budget check read all 40K lines of the ledger, which took 42 ms, and a request makes 5-6 checks. Now the ledger keeps running totals and reads only the new lines, in 0.02 ms.

**The lesson.** Always check that stages add up to the total. The gap is untimed work.

## B. Where the time goes

### 11. Where does your latency come from?

**Answer.** A chain of serial network calls to outside services: Voyage embed, Voyage rerank, the Anthropic S2 check, the Anthropic answer, and then the Anthropic quote calls. Almost no time is spent on our own CPU.

| stage (smoke P50) | time |
|---|---:|
| retrieve (rerank 1.3 s, knn 0.4, embed 0.4, bm25 0.2) | 2.8 s |
| S2 sufficiency check | 3.6 s |
| answer (streamed) | 3.2 s |
| quotes (after the answer) | 2.2 s |
| **first token** | **8.0 s** |
| answer ready | 9.0 s |
| end to end | 11.1 s |

First token ≈ retrieve 2.8 + S2 3.6 + the model's first token about 1.6. The S2 check is the biggest single block, at about 45% of the wait for the first token.

### 12. Where does your P99 come from?

**Answer.** Mostly from the outside services varying:
- Rerank took 1.3 s in one request and 2.4 s in another; embed took 0.4 s and 1.0 s.
- Retries after rate-limit or overload errors (429, 529) add waits on top.
- Long answers mean more quote groups.

**Fan-out.** Quotes run up to 4 groups in parallel, and the step ends when the slowest group ends. A step that waits on N calls inherits the worst of N. If each call has a 5% chance of being slow, the chance that at least one of 4 is slow is 1 − 0.95⁴ ≈ 19%. This is the "Tail at Scale" effect: at 100 backends, a 1-in-100 slow call slows 63% of requests.

**Be honest about.** We have no real P99 yet. The load test gives it.

### 13. Why does local OpenSearch take 200-400 ms for a search?

**Answer.** Not verified yet. Each search returns 300 hits, on Docker on a Mac. The first check is to compare the `took` value OpenSearch reports (time spent inside the engine) with our client time:
- If `took` is small, the cost is moving and parsing the 300 results.
- If `took` is large, the cost is in the index itself, such as the HNSW `ef_search` setting or the JVM heap.

Don't guess in an interview: say what you would check.

### 14. Why does the reranker cost 1.3 s?

**Answer.** We send the top 100 fused chunks, each with its metadata header and up to about 400 tokens, so one call carries tens of thousands of tokens. The reranker's time grows with the number of tokens. The levers are reranking fewer chunks (say 50) or sending shorter text. Both can cost recall, which D25 measured as the reason the reranker was worth having. So any cut needs the retrieval eval run again.

## C. Cutting it

### 15. How would you cut TTFT or P99 in half?

**Answer.** In order of time saved for the quality risk. Each one is checked against the evals before it ships (Gate G).
1. **Run S2 in parallel with the plain answer.** Start both at once. If S2 says `candidates`, cancel the plain answer and restart with the candidates prompt. This takes about 3.6 s off TTFT for every question that stays plain. The cost is the wasted plain-answer tokens on `candidates` questions, so first measure how often S2 says `candidates`.
2. **Rerank fewer chunks, or drop the reranker.** This saves up to about 1.3 s, and costs recall.
3. **Caches.**
   - Cache query embeddings.
   - Cache answers to exact repeat questions.
   - Use prompt caching for the fixed part of the prompt.

   With permissions (ACLs), the cache key must include the user's permission set, or one user's answer leaks to another.
4. **Hedged requests** for the reranker or embedder: if a call takes longer than its P95, send a second one and use whichever answers first. This cuts the tail for a few extra calls.
5. **Host close to the services' regions,** to cut network round trips.
6. **A smaller context,** for less prefill time before the first token.

Quotes are already off the critical path: they arrive after the answer, while the user is reading.

### 16. Why streaming, and why server-sent events (SSE)?

**Answer.** Streaming changes what the user feels. The sources show at about 3 s and the text starts at about 8 s, instead of a blank screen until 9-11 s.

SSE is one-way, from server to client, over plain HTTP. That is all we need, and it is simpler than WebSockets. FastAPI has SSE built in.

**Be honest about.** A proxy in front of the app can buffer the stream and undo it, which is common with nginx. So check streaming on the deployed host, not only locally.

### 17. Latency vs throughput: how many users can it serve?

**Answer.** By Little's law, the number of requests in flight = throughput × latency. With about 11 s per request and 4 users, throughput ≈ 4 / 11 ≈ 0.36 requests per second. Serving 10 requests per second at the same latency needs about 110 requests in flight. At that point the rate limits of Anthropic and Voyage stop us before our server does.

On our side, one uvicorn worker runs each step of the streaming generator in a thread pool, and the threads mostly wait on the network.

### 18. Why does latency change when more users arrive?

**Answer.** Because resources are shared:
- the services' rate limits, which lead to retries;
- OpenSearch's search threads;
- the server's thread pool;
- Python's GIL for the small CPU parts, such as fusion and token counting.

Comparing 1 user with 4 users splits the time into work and waiting: if P50 rises at 4 users, the extra is queueing, not work.

### 19. What latency target (SLO) would you set?

**Answer.** We set it from the load test, not before it. The shape would be:
- first token P95 under a fixed number of seconds;
- end to end P95 under another;
- errors under 1%.

All three are measured on the client. For internal search, a few seconds is acceptable if the user sees progress, and they do: the sources show at about 3 s.

### 20. How do latency and cost trade off here?

**Answer.** A question costs about $0.003 now. Running S2 in parallel spends extra tokens on plain answers that are thrown away, and hedging pays for duplicate calls. Both buy latency with money. Dropping the reranker saves both time and money but costs recall. Every option is a three-way trade between latency, cost and quality, which is why Gate G puts all three numbers in one table.

## Sources

- Dean and Barroso, "The Tail at Scale", CACM 2013: https://www.andrew.cmu.edu/user/gaurij/18-847F-Readings/tail_at_scale.pdf
- Summary of the paper: https://blog.acolyer.org/2015/01/15/the-tail-at-scale/
- Coordinated omission (Gil Tene's thread): https://groups.google.com/g/mechanical-sympathy/c/icNZJejUHfE
- ScyllaDB, "On Coordinated Omission": https://www.scylladb.com/2021/04/22/on-coordinated-omission/
- Redis, P99 latency: https://redis.io/blog/p99-latency/
- NVIDIA RAG performance methodology (per-stage timers, TTFT): https://docs.nvidia.com/rag/2.5.0/perf-benchmarks.html
