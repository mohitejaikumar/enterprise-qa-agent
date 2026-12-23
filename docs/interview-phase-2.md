# Phase 2 interview answers

Model answers to the five end-of-phase questions on retrieval: hybrid search, fusion, metadata and the reranker. The numbers come from `EVALS.md` (E12-E16) and `DECISIONS.md` (D23-D26). They are on the 50K-document subset unless a line says otherwise. Say the answers in your own words; the numbers are what make them credible.

## 1. What does a reranker do that BM25 and vector search cannot? Why did ours add 7 points of recall@10 but 15 of MRR?

**Answer.** BM25 counts shared words. A vector search compares two summaries that were made separately: one vector for the question, one for the chunk. A reranker (a cross-encoder) reads the question and the chunk *together*, so every word of the question can look at every word of the chunk. It can tell that "low bit math" and "precision annealing" are about the same thing, or that a chunk mentions the right incident but answers a different part of the question.

This costs one model call per (question, chunk) pair, so it cannot search 200K chunks. It only reorders a short list that the cheap searches found. Ours reorders the fused top 100.

**Why MRR rose twice as much.** Fused search already had most of the gold documents near the top. Recall@10 was 0.864 on dev and recall@50 was 0.937. They were in the list, just not first.
- Recall@10 only asks whether a gold document is anywhere in the top 10, so moving one from rank 8 to rank 1 does not change it.
- MRR is 1 / the rank of the first gold document, so that same move takes it from 0.125 to 1.
- So the reranker's main work is ordering:
  - dev: MRR 0.775 to 0.927, recall@10 0.864 to 0.934 (E13);
  - test: MRR 0.812 to 0.954 (E16).
- The biggest gain was on reworded ("semantic") questions: test recall@10 0.700 to 0.920.

**Why rank 1 matters to us.** The answering model reads a limited budget of tokens, and the first chunks are the ones that always fit. Answer words found in 2,000 tokens rose from 0.777 to 0.883 on test.

**Be honest about.**
- It pushed a gold document out of the top 10 in 14 dev questions, mostly multi-part ones. It scores each chunk against the *whole* question, so a document that answers one part loses to near-duplicates that match more of it (learning 33).
- The bigger rerank-3 was no better and was slower. Two open models on the laptop's GPU were weaker and took 3.5-5.5 s per question.

## 2. How does RRF work, and why did you drop the tuned fusion weights?

**Answer.** Reciprocal rank fusion gives each chunk a score of 1 / (k + rank) from each list and adds them up, with k = 60.
- Example: a chunk ranked 1st by BM25 and 20th by vectors scores 1/61 + 1/80.
- It uses only ranks, never the raw scores. BM25 scores (around 5-30) and cosine similarities (around 0.2-0.6) are on different scales, and RRF never has to make them comparable.

**The weights experiment (E13).** We tried weighted RRF: w / (k + BM25 rank) + (1 − w) / (k + dense rank), over 28 settings of k and w.
- The best setting tied plain RRF exactly: 0.864 recall@10.
- To check whether any setting was really better, we used 5-fold cross-validation: choose the best setting on four fifths of the questions, then score it on the fifth.
- The five folds picked four different settings. On the questions they had not seen, they scored 0.020 lower than plain RRF.

**Lesson.** A flat grid whose peak sits on the default means the differences are noise. Picking the peak fits our 282 dev questions, not the data. Without the held-out folds, the best cell would have looked like a free gain.

## 3. Why is the metadata header in BM25 and the reranker but not in the vectors? Why did "February 2026" not match in `qst_0190`?

**What the header is.** One line per document, put in front of each of its chunks: source, author, dates, status, labels and the source's own fields. For example: `Source: Jira | Author: Daniel Kim | Date: 2026-03-11 | Status: In Progress | key: INT-100901 | priority: P1 …`. Every chunk of a document gets the same header, because search works on chunks.

**Why not the vectors.**
1. The header holds exact values: dates, names, ids. BM25 matches exact words. The reranker reads them and understands them. An embedding captures meaning and blurs exact values: two dates a month apart embed almost the same, and an id has no meaning to capture.
2. The reranker already reads the header for the final order. In the vectors it could only add candidates that BM25 already brings in.
3. It would mean embedding all 209K chunks again, about 70M of our remaining free tokens, and the full-corpus run would cost about $1.40 more.

So it was not measured, and this is the open question if it comes up.

**Result (E15, dev).** MRR +0.017 (+0.005 to +0.031) and answer words +0.008, for 34% more reranker tokens. Broad counting questions can lose. In `qst_0439`, the long headers of other incident documents matched "incident" better.

**Why "February" did not match.** OpenSearch's standard analyzer splits `2026-02-18` into the tokens `2026`, `02` and `18`. "February" is not `02`, so BM25 never matched the month.

What happened instead:
- The header's other words, `2026` and its labels, lifted the page from outside BM25's top 300 to rank 41. Fusion put it at 73, inside the reranked top 100.
- The reranker then ranked it 1st, with or without the header in its input.

So the header's job here was to get the page into the list. Understanding the date is something only the reranker can do.

**Be honest about.** I first wrote that the date matched. Tracing the ranks step by step showed that it did not, and the record was corrected.

## 4. P99 is 2.2 s. Where does it come from, and how would you halve it?

**Where it comes from** (test, E16):

| Step | P50 | P99 |
|---|---:|---:|
| BM25 + k-NN | 31 ms | 54 ms |
| rerank | 653 ms | 2,210 ms |
| question embedding (not in the table above) | about 350 ms | – |

The reranker is 95% of search time and almost all of its tail. It is a network call to Voyage carrying about 50K tokens: 100 chunks plus their headers.

**What we already know** (E13). Reranking 50 chunks instead of 100 cut P99 from 2,071 to 1,746 ms and P95 from 1,380 to 917 ms, but P50 only from 632 to 601 ms. Recall@10 fell from 0.934 to 0.915 and MRR from 0.927 to 0.918. So halving the input cuts the tail but not the typical request. Much of the time is fixed per call.

**Options, cheapest first:**

| Option | What it does to latency | What it costs in quality |
|---|---|---|
| Embed the question while BM25 runs, not before it | saves most of BM25's ~30 ms on every query | none |
| Hedged request: send a second rerank call if the first takes longer than about P95, and use whichever returns first | aimed directly at P99 | none; costs up to 2x tokens on the slow 5% |
| Rerank the top 50 | P99 −16%, P95 −34% (measured) | recall@10 −0.019, MRR −0.009 (dev) |
| Drop the header from the reranker's input | 34% fewer tokens; latency not measured | MRR −0.012 (dev) |
| Cache answers for repeated questions | removes the call on cache hits | none, but only helps repeated questions |
| Host a reranker on a GPU server | no network trip to Voyage | open models were weaker; a hosted server costs money |
| No reranker | about −650 ms at P50 | recall@10 −7 points, MRR −15 points |

To actually halve P99 I would try hedging plus top 50 first, and measure both. Gate G (Phase 4) decides with the end-to-end numbers.

**Be honest about.** These are laptop numbers, without load and without the answer generation, which is several seconds by itself (Phase 0: P50 3.4 s). End to end, generation will dominate.

## 5. "Everything is on a 50K subset. What happens on 512K?"

**Answer.** The subset contains every gold document for the test questions, plus 10 times fewer distractors than the full corpus. So our numbers are upper bounds, and we say so.

**What drops most.** First-stage recall: whether the gold document reaches the top 100 that the reranker sees.
- The reranker can only reorder what it is given. On dev, fused recall@50 is 0.937 on the subset, and that ceiling falls when 460K more documents compete for the same 300 slots.
- The dataset also plants near-duplicates on purpose. In `qst_0256`, one already pushed a gold document from 4 to 37.

**Does the reranker help more or less?** Relatively more, absolutely less. With more look-alikes there is more ordering to fix, which is exactly the reranker's strength. But its final recall is capped by the shrinking first stage.

**What I can and cannot claim.**
- Phase 0 BM25 dev recall@10 was 0.664 on whole documents of the full corpus, against 0.804 for chunks of the subset. We did not separate how much of that gap comes from chunking and how much from fewer distractors.
- Two more things would need checking on the full corpus. HNSW recall can fall in a larger graph at the same ef_search, so overlap with exact search would need measuring again. And 2.1M vectors need about 4.3 GB of memory even in fp16.

**What we decided (D26).** Not to spend about $10 now.
- Before deployment, a gate chooses between three options: the full run, a free partial run (BM25 with the header plus the reranker, no new vectors), or deploying the subset with the gap stated.
- I had recommended the free partial run now. The owner chose to wait, accepting that Phase 3 is tuned on optimistic retrieval.
