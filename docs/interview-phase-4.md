# Phase 4 interview questions, with answers

Phase 4 built the streaming app, load-tested it and fixed what the tests found. These are the
questions an interviewer is likely to ask about that work, each answered with our own numbers.
Longer drills are in `docs/interview-latency.md` (how latency was measured) and
`docs/capacity-and-scale.md` (capacity, scale, 23 questions).

---

**1. Walk me through what happens between pressing Enter and the first word on screen.**

The browser POSTs to `/api/ask`, and FastAPI streams server-sent events back. The stages are:
1. Search: embed the question, then BM25 and k-NN together, then RRF, then a rerank of the top 100.
   P50 1.4 s, P99 3.7 s.
2. The sufficiency check S2, the plain answer and the candidates answer all start at once (A3, D30).
   The client sees nothing until S2 picks one; the other answer is cancelled.
3. Tokens stream with `[n]` markers.
4. After the answer, parallel calls find a word-for-word quote for each citation.

At 24 users, time to first token was P50 4.5 s and P99 9.5 s (E32).

*Be honest about:* the first token waits for S2. That is a deliberate trade, covered in question 3.

---

**2. Your first load test stopped at 12 users with no CPU or memory saturated. What was the bottleneck?**

A thread hop. The pipeline was a sync generator, and FastAPI streams a sync generator through
`iterate_in_threadpool`. That makes one `run_sync` call per event, from a 40-thread pool, and an
answer is about 90 events. Under load, every token waited in line for a pool thread.

E33 faked the paid APIs, so that only our server was being measured. It flattened at about
3.1 questions/s, and the P50 for the answer rose to 22.2 s at 96 users. After the async rewrite
(D31), the same test at 96 users gave 9.76 questions/s with an answer P50 of 3.9 s. Throughput then
grew linearly to 16.3 questions/s at 160 users (E34).

*Lesson:* no resource being saturated means you are waiting on a queue: a pool, a lock or a
connection limit.

---

**3. Why is P99 time to first token still about 10 s, and how would you halve it?**

It is mostly search P99 (3.7 s) plus S2 P99 (6.4 s), because the answer is held until S2 decides.
A3 already took 3.4 s off the P99 (−4.8 to −2.1 s, `docs/ablations.md`).

To halve it:
- **Stream the plain answer before S2 decides,** and swap it if S2 says "candidates". This gives up
  some of D29's protection: S2 halved wrong answers on hidden evidence (26 → 13 of 282).
- **A smaller context:** fewer input tokens for both S2 and the answer.
- **Rerank the top 50 instead of 100:** rerank time falls, recall@10 drops 0.019.
- **Cache answers** for repeated questions, keyed by the user's ACL set.

I kept S2 in front because a confident wrong answer costs more in company search than 5 s of
waiting.

---

**4. How did you load-test, and what makes those numbers trustworthy?**

- **Setup:** locust with step load, from 1 up to 24 users with real APIs, and up to 160 with the
  paid APIs faked. Wait time was 0 and the questions were the 300 dev questions.
- **Stop rule:** time to first token P99 ≤ 12 s and errors ≤ 1%.
- **Checks:**
  - Little's law on every step: in flight = throughput × latency.
  - Client and server timings compared.
  - Retries counted from the request log.

The fakes replay latency distributions recorded from real calls. E35 then ran real Anthropic with
only the reranker faked, and matched the fakes: 4.90 against 4.72 questions/s at 48 users, with the
same P99.

*Limits:*
- It is a closed loop, so it hides coordinated omission.
- P99 from 100-200 samples is noisy.
- The 30 s bursts fitted inside Anthropic's token bucket, so the sustained rate limit was not tested.

---

**5. What limits throughput now, and what would 10,000 users need?**

Our server is no longer the limit: 16.3 questions/s, with the limit not found (E34). The first wall
is Anthropic's 10M input tokens a minute. At 32.2K input tokens per question, that is about
5.2 questions/s sustained.

10,000 users asking 10 questions a day gives:
- 3.5 questions/s on average;
- about 10 at peak, so about 19M input tokens a minute.

Fixes, cheapest first:
- prompt caching;
- a smaller context;
- an ACL-keyed answer cache;
- a higher Anthropic tier;
- overflow to a second model;
- admission control.

Cost is about $0.0052 per question, about $520 a day. Details in `docs/capacity-and-scale.md`.

---

**6. Why async rather than more threads? Doesn't Python's GIL stop threads anyway?**

The GIL is released while a thread waits on I/O, so threads do overlap network calls. The sync
version was limited by the pool size, not by the GIL.

For I/O-bound work, async gives the same overlap on one thread without:
- per-thread memory;
- a pool cap;
- switching costs.

A cancel also closes the stream at once. Threads are still the right tool when a library only
blocks (`asyncio.to_thread`). CPU-bound work needs processes, not threads.

---

**7. A3 starts three model calls and throws one away. Isn't that wasteful?**

Yes, on purpose. Cost per question went from $0.0033 to $0.0042 (+27-29%). The +40% we estimated
was too high, because a cancelled answer stops early. In return, P99 time to first token at
12 users fell from 14.0 s to 9.9 s, and P50 from 6.8 s to 4.4 s.

The cancelled call's tokens are billed up to the cancel, and we log that amount as a lower bound.
At 10,000 users that is about $90 a day for the faster first token. It is a product decision, so it
is recorded as one (D30).

---

**8. How do you know which component earns its place?**

From ablations with paired bootstrap intervals over the same questions, using cached results at $0
(`docs/ablations.md`):
- **Retrieval, dev:** the reranker adds +0.070 recall@10 and +0.151 MRR. RRF fusion over BM25 adds
  +0.060. Extra fields and the metadata header add about +0.005.
- **Answers:** the quote step does not change the answer text. The S2 route moves dev correctness by
  −0.010, which is noise. Its value is on hidden evidence.
- **Noise floor:** five reruns of the same system span 0.783-0.820 correctness, so gaps under
  3-4 points are not real.
- **What the ablation cannot separate:** the corpus confound. Part of the correctness gain from
  E5 to E17 comes from the smaller corpus.

---

**9. Every sentence has a citation. How do you stop the citations lying?**

- Citations come with quotes. A second call finds a word-for-word quote in the cited block for each
  sentence, and the app highlights only quotes that are found exactly. On test, 98.1% pass.
- The precision metric is strict: a citation counts only when its quote appears in the chunk
  (0.943 on test).
- The judge was itself tested with planted citation errors, and caught 47 of 50.

*Be honest about:* not every sentence cites. Test answers cite 84% of their claims.

---

**10. Permissions: Slack DMs and private channels can't leak through search. Where do you enforce them?**

At retrieval time, as a filter inside both BM25 and k-NN, before ranking. The reranker and the
model then never see a forbidden chunk.

Two alternatives are weaker:
- **Post-filtering the top k** can leave a user with few or no results.
- **Checking only at answer time** has already leaked the text to the model.

What remains:
- ACL changes have to reach the index quickly;
- groups must be expanded;
- every cache must be keyed by the user's ACL set.

The design and the measured leak tests are in `docs/permissions.md`.
