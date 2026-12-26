# Resume bullets

**Enterprise Search with Citations** · Python, FastAPI, OpenSearch, Claude Haiku 5.5, Voyage AI

Data: [EnterpriseRAG-Bench](https://arxiv.org/abs/2605.05253) (Onyx, 2026, MIT). It is a public benchmark of one synthetic company's internal knowledge: 512K Slack, Gmail, Jira, Linear, Confluence and GitHub documents, plus 500 questions with gold answers and gold source documents. All results are on a 50K-document subset (209K chunks), with a frozen 300-question dev set and a 200-question held-out test set.

- Built a question-answering system over EnterpriseRAG-Bench, a 50K-document Slack, Gmail, Jira and Confluence corpus. It raised held-out recall@10 from 0.834 to 0.955 and MRR from 0.737 to 0.954, by combining BM25 with vector search (OpenSearch HNSW, RRF) and reranking the top 100.
- Raised held-out answer correctness from 0.580 to 0.815 at 0.943 citation precision, by making Claude cite a source for every sentence and checking each cited quote word for word against the source.
- Built an LLM-as-judge eval that agrees 50 of 51 times with hand labels and catches 47 of 50 planted citation errors, at 1/26 the cost of the larger judge model.
- Cut P99 time to first token from 14.0 s to 9.9 s, by running the sufficiency check and both answer drafts in parallel. An async rewrite of the streaming server raised its throughput 3.2× (3.02 to 9.76 questions/s, with the APIs replaced by stubs).
- Kept the cost to $0.0042 per question and about $30 across 35 logged experiments, by caching every pipeline stage and enforcing budget caps per provider.

## Number sources

| # | Number | Source | Set |
| --- | --- | --- | --- |
| data | 511,962 documents, 500 questions; 50K-document subset, 209,155 chunks; 300 dev / 200 test | `DATA.md`; `DECISIONS.md` D4, D26 | – |
| 1 | Recall@10 0.834 (BM25) → 0.955; MRR 0.737 → 0.954 | `EVALS.md` E12 (BM25), E16 (final stack) | test, 188 questions with gold documents |
| 1 | Stack: voyage-4-lite, OpenSearch HNSW fp16, RRF k=60, rerank-3-lite on the top 100 | `DECISIONS.md` D21, D22, D23 | chosen on dev |
| 2 | Correctness 0.580 → 0.815 | `EVALS.md` E6 (Phase 0 baseline), E30 (final pipeline) | test, 200 questions |
| 2 | Citation precision 0.943, strict rule: the quote must appear word for word in the cited chunk | `EVALS.md` E30; `DECISIONS.md` D27 | test |
| 3 | 50/51 citations agree with the owner's hand labels | `EVALS.md` E2 | 30 hand-labelled dev answers |
| 3 | 47/50 fresh planted errors caught | `EVALS.md` E4 | calibration set; an LLM planted the errors |
| 3 | 1/26 cost: gpt-6-luna $0.34 vs gpt-5.4 $8.97 per 300 answers | `DECISIONS.md` D17 | – |
| 4 | TTFT P99 14.0 s → 9.9 s at 12 users | `EVALS.md` E31 → E32; `DECISIONS.md` D30 | load test, real APIs |
| 4 | 3.02 → 9.76 questions/s at 96 users | `EVALS.md` E33 → E34; `DECISIONS.md` D31 | load test, paid APIs replaced by stubs, so this is our server's capacity |
| 5 | $0.0042 per question | `EVALS.md` E32 | load test, real APIs |
| 5 | About $30 = $18.34 Anthropic + $11.75 OpenAI; Voyage $0 (free tokens) | `EVALS.md` E35 and E30 running totals; caps in `DECISIONS.md` D9 | – |
| 5 | 35 experiments | `EVALS.md` E1-E35 | – |

Scope, so that no bullet overclaims: the project was built and measured on one laptop and was intentionally not deployed (D32). The benchmark data is synthetic: language models wrote the documents.
