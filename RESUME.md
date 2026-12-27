# Resume bullets

**Enterprise Search with Citations** · Python, FastAPI, OpenSearch, Claude Haiku 5.5, Voyage AI

Data: [EnterpriseRAG-Bench](https://arxiv.org/abs/2605.05253) (Onyx, 2026, MIT). It is a public benchmark of one synthetic company's internal knowledge: 512K documents from nine tools (Slack, Gmail, Jira, Linear, Confluence, GitHub and others), plus 500 questions with gold answers and gold documents. Retrieval and answer results are on the **full corpus**, on held-out test questions.

- Built a cited question-answering system over 512K documents from nine workplace tools (EnterpriseRAG-Bench: Slack, Gmail, Jira, Confluence and others), raising held-out recall@10 from 0.71 to 0.84 and MRR from 0.61 to 0.83 (n=188) with hybrid BM25/vector search over 2.1M chunks and reranking.
- Raised held-out answer correctness from 0.58 to 0.67 (n=200; paired 95% CI +2 to +15 points; same prompt and model) by answering from reranked chunks instead of BM25 documents; 81% of claims carry a citation, and every quote is checked word for word before it is highlighted (0.92 citation precision).
- Validated the LLM judge at 1/26 the cost of a larger one: it matched my hand labels on 27 of 30 answers for correctness (κ 0.80), with no false passes, and caught 94% of 50 unseen planted citation errors (63% on an earlier set before a prompt fix).
- Cut P99 time to first token by 29% (14.0 s to 9.9 s at 12 concurrent users), by running the sufficiency check and both answer drafts in parallel, at $0.0042 per question.

## Number sources

| # | Number | Source | Set |
| --- | --- | --- | --- |
| data | 511,962 documents from nine tools, 500 questions; 2,131,547 chunks; 300 dev / 200 test | `DATA.md`; `EVALS.md` E37 | – |
| 1 | Recall@10 0.714 → 0.835 (+12.1 points, paired 95% interval +6.9 to +17.6); MRR 0.614 → 0.827 (+21.3) | `EVALS.md` E1 (BM25, whole documents), E37 (final stack); `README.md` "The full corpus" | test, the 188 test questions that have gold documents, full corpus |
| 1 | Stack: voyage-4-lite, OpenSearch HNSW fp16, RRF k=60, rerank-3-lite on the top 100; chosen on dev on a 50K subset, then run unchanged on the full corpus | `DECISIONS.md` D21-D23, D25, D26 | chosen on dev |
| 2 | Correctness 0.580 → 0.665 (paired +0.085, +0.020 to +0.150) | `EVALS.md` E6 (baseline), E37 (final) | test, n=200, full corpus |
| 2 | Why "by": same corpus, prompt and model; the context changed, and quotes and the S2 route add no correctness on dev (D27, E28) | `EVALS.md` E28, E37; `docs/ablations.md` | dev, test |
| 2 | Citation precision 0.924, strict: the quote must be word for word in the cited chunk | `EVALS.md` E37; `DECISIONS.md` D27 | test, full corpus |
| 2 | 80.7% of claims (1,299/1,610) have a citation; 93.3% of cited sentence-chunk pairs have a word-for-word quote; the app highlights only those | `EVALS.md` E37 | test, full corpus |
| 3 | 47/50 planted errors caught (84-98%) on a fresh set written after the prompt fix; 29/46 on the first set before it; 50/51 hand-labelled citations agree (most labels were "supported", so this alone says little) | `EVALS.md` E2, E3, E4 | calibration sets from dev answers; an LLM planted the errors |
| 3 | Correctness agrees with my labels on 27/30 (95% interval 0.74-0.97), κ 0.80; 0 false passes of 12 answers I rejected (upper 95% bound about 26%), all 3 disagreements are the judge rejecting answers I accepted; labels are on Phase 0 baseline answers only | `EVALS.md` E2; `calibration/labels.md` | 30 dev answers, BM25 baseline |
| 3 | 1/26 cost: gpt-6-luna $0.34 vs gpt-5.4 $8.97 per 300 answers | `DECISIONS.md` D17 | – |
| 4 | TTFT P99 14.0 s → 9.9 s at 12 users | `EVALS.md` E31 → E32; `DECISIONS.md` D30 | load test, real APIs, 50K-subset index (full-corpus retrieval adds about 0.35 s at P99, E37) |
| 4 | $0.0042 per question | `EVALS.md` E32 | load test, real APIs |

The benchmark data is synthetic: language models wrote the documents.
