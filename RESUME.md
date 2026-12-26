# Resume bullets

**Enterprise Search with Citations** · Python, FastAPI, OpenSearch, Claude Haiku 5.5, Voyage AI

Data: [EnterpriseRAG-Bench](https://arxiv.org/abs/2605.05253) (Onyx, 2026, MIT). It is a public benchmark of one synthetic company's internal knowledge: 512K documents from nine tools (Slack, Gmail, Jira, Linear, Confluence, GitHub and others), plus 500 questions with gold answers and gold documents. All results here are on a **50K-document subset**: every gold document, plus distractors sampled from all nine sources in proportion. Fewer distractors make retrieval easier, so these numbers do not compare with full-corpus results.

- Built a cited question-answering system over a 50K-document subset of EnterpriseRAG-Bench (Slack, Gmail, Jira, Confluence), raising held-out recall@10 from 0.83 to 0.96 (n=188) with hybrid BM25/vector search and reranking.
- Raised held-out answer correctness from 0.58 to 0.82 (n=200, same prompt and model) with reranked chunks in place of BM25 documents; answers cite 84% of claims, and every quote is checked word for word before it is highlighted (0.94 citation precision).
- Validated the LLM judge against 50 planted citation errors (94% caught, up from 63% before a prompt fix) and 30 hand-labelled answers, at 1/26 the cost of the larger judge.
- Cut P99 time to first token by 29% (14.0 s to 9.9 s at 12 concurrent users), by running the sufficiency check and both answer drafts in parallel, at $0.0042 per question.

## Number sources

| # | Number | Source | Set |
| --- | --- | --- | --- |
| data | 511,962 documents from nine tools, 500 questions; subset = all gold documents + distractors in proportion to source, 50K documents, 209,155 chunks; 300 dev / 200 test | `DATA.md`; `DECISIONS.md` D4, D26 | – |
| 1 | Recall@10 0.834 → 0.955 (+12.1 points, 95% interval +7.5 to +17.0); MRR 0.737 → 0.954 | `EVALS.md` E12 (BM25), E16 (final stack); `README.md` Phase 2 | test, the 188 test questions that have gold documents |
| 1 | Stack: voyage-4-lite, OpenSearch HNSW fp16, RRF k=60, rerank-3-lite on the top 100 | `DECISIONS.md` D21-D23, D25 | chosen on dev |
| 2 | Correctness 0.580 → 0.815 (95% interval 0.755-0.865) | `EVALS.md` E6 (baseline), E30 (final) | test, n=200 |
| 2 | Why "by": same prompt and model, only the context changed; dev correctness 0.587 → 0.810 (paired +0.167 to +0.283). Caveat: the baseline searched the full corpus and the new run the subset. A projection from the cache credits about +0.148 of the +0.223 to the smaller corpus and +0.075 (+0.021 to +0.130) to chunks and the search stack; not measured directly (`docs/ablations.md`). Quotes and the S2 route add no correctness (D27, E28) | `EVALS.md` E5 → E17 | dev, n=300 |
| 2 | Citation precision 0.943, strict: the quote must be word for word in the cited chunk | `EVALS.md` E30; `DECISIONS.md` D27 | test |
| 2 | 84.0% of claims (1,188/1,414) have a citation; 98.1% of quotes shown pass the word-for-word check | `docs/ablations.md` 2e, from E30's cache | test |
| 3 | 47/50 planted errors caught (84-98%); 29/46 before the fix; 50/51 hand-labelled citations agree (most labels were "supported", so this alone says little) | `EVALS.md` E2, E3, E4 | calibration sets from dev answers; an LLM planted the errors |
| 3 | 1/26 cost: gpt-6-luna $0.34 vs gpt-5.4 $8.97 per 300 answers | `DECISIONS.md` D17 | – |
| 4 | TTFT P99 14.0 s → 9.9 s at 12 users | `EVALS.md` E31 → E32; `DECISIONS.md` D30 | load test, real APIs |
| 4 | $0.0042 per question | `EVALS.md` E32 | load test, real APIs |

Scope, so that no bullet overclaims: the project was built and measured on one laptop and was intentionally not deployed (D32). The benchmark data is synthetic: language models wrote the documents.
