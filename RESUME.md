# Resume bullets

**Enterprise RAG Search with Quote-Verified Citations** | Python, FastAPI (async, SSE), OpenSearch (BM25, HNSW), Claude, Voyage AI, OpenTelemetry, Langfuse, Locust, pytest

Data: EnterpriseRAG-Bench (Onyx, arXiv 2605.05253): 512K docs from 9 enterprise tools; frozen held-out test split; BM25 baseline reproduces the paper's recall@10 exactly.

- Engineered hybrid RAG over 2.1M chunks (BM25 + vector search on OpenSearch HNSW, RRF fusion, LLM query rewriting, reranking), raising held-out recall@10 from 0.71 to 0.87 and judged answer correctness from 0.58 to 0.71.
- Settled design trade-offs with 49 logged evals (paired bootstrap CIs), scored by an LLM-as-a-judge calibrated to human labels (Cohen's κ 0.80) that caught 94% of planted citation errors.
- Enforced citations via word-for-word quote verification (0.93 citation precision); a pre-answer sufficiency check cut confident wrong (hallucinated) answers 45-50% on evidence-removed dev questions, with no added refusals.
- Built permission-aware retrieval with fail-closed ACL pre-filtering (synthetic ACLs): 0 leaks across 846 user-question pairs and adversarial attacks; post-filtering, the rejected design, left 67% of narrow-access queries empty.
- Raised SLO-compliant capacity ≥3.7x (0.69→2.56 q/s, Locust load tests) by running the sufficiency check and both answer drafts speculatively in parallel, trading +29% cost per query.
- Instrumented OpenTelemetry tracing to Langfuse (per-stage spans; tokens and cost per Claude call) and guarded quality with a pass^5 regression suite and 563 pytest tests.

Trimmed 2026-12-28 to 2-3 headline numbers a bullet (17 in all, from about 25). The table keeps the dropped numbers (MRR, the CI, 26x, 97K users, 390 attacks, k-NN recall, 3.2x async, 212 questions) as interview backup.

Written 2026-12-28 by a critic-optimizer loop (two agents, 5 rounds, approved at 9.3/10); every number below was checked against its source.

## Number sources

| # | Number | Source | Set |
| --- | --- | --- | --- |
| data | 511,962 documents from nine tools; 300 dev / 200 test, frozen, never tuned on test; arXiv 2605.05253 | `DATA.md`; `DECISIONS.md` D4 | – |
| data | BM25 recall@10 68.4 = the paper's 68.4, overall and in every category | `EVALS.md` E1 | 470 labelled questions |
| 1 | 2,131,547 chunks | `EVALS.md` E37 | full corpus |
| 1 | Recall@10 0.714 → 0.874; MRR 0.614 → 0.864 | `EVALS.md` E1 → E42 | test, n=188 (questions with gold documents), full corpus |
| 1 | Stack: Claude Haiku rewriting, voyage-4-lite, OpenSearch HNSW, RRF k=60, rerank-3-lite on the fused top 300 | `DECISIONS.md` D21-D23, D25, D34 | chosen on dev |
| 1 | Correctness 0.580 → 0.705, paired +0.125 (95% CI +0.055 to +0.190); judge gpt-6-luna | `EVALS.md` E6 → E42 | test, n=200, full corpus |
| 2 | 18 eval-settled decisions: D16-D18, D20-D25, D27-D31, D33-D36 (the other D-records are scoping or owner policy) | `DECISIONS.md` | – |
| 2 | 49 eval runs E1-E49; paired bootstrap 95% CIs (10,000 resamples) | `EVALS.md`; `docs/ablations.md` | – |
| 2 | 26x: gpt-6-luna $0.34 vs gpt-5.4 $8.97 per 300 answers (no equal-accuracy claim: gpt-5.4 κ 0.86) | `DECISIONS.md` D17; `EVALS.md` E2 | – |
| 2 | κ 0.80, 27/30 agree with my labels, 0 false passes | `EVALS.md` E2; `calibration/labels.md` | 30 dev answers, BM25 baseline |
| 2 | 94% = 47/50 planted citation errors caught, fresh set written after the prompt fix | `EVALS.md` E4 | errors planted by an LLM |
| 3 | Citation precision 0.929, strict: the quote must be word for word in the cited chunk | `EVALS.md` E42; `DECISIONS.md` D27 | test, full corpus |
| 3 | Confident wrong full answers with gold evidence hidden: 26 → 13 and 40 → 22 (45-50%); false refusals 9 → 9 | `EVALS.md` E28; `DECISIONS.md` D29 | dev, hidden-evidence runs |
| 4 | Synthetic ACLs (the benchmark ships none): 97,403 users, 50 groups | `DECISIONS.md` D33; `docs/permissions.md` 4c; `EVALS.md` E49 | full corpus |
| 4 | 0 leaks in 846 (question, user) pairs and 390 attacks; filtered k-NN recall@300 vs exact 0.989 / 0.978 / 0.999 (asker / colleague / guest) | `EVALS.md` E49 | dev, 282 questions, full corpus |
| 4 | Post-filtering: a one-group guest got 0 chunks in 67.0% of pairs | `EVALS.md` E49 | dev, full corpus |
| 5 | SLO target A: TTFT P99 ≤ 12 s, errors ≤ 1% | `EVALS.md` E31 Config | – |
| 5 | ≥3.7x: 0.69 q/s (E31, last step inside the SLO: 8 users; 12 users failed at TTFT P99 14.0 s) → 2.56 q/s (E32, 24 users, every step passed, limit not found) | `EVALS.md` E31, E32; `DECISIONS.md` D30 | load test, real APIs, 50K-subset index, stack before D34 |
| 5 | Not in the bullet: at the same 12 users, TTFT P99 14.0 → 9.9 s and P50 6.8 → 4.4 s; E32's worst P99 at any step 9.9 s | `EVALS.md` E31, E32 | same |
| 5 | Speculative: S2, the plain answer and the candidates answer start together; the one S2 picks is shown, the other cancelled (A3) | `DECISIONS.md` D30 | – |
| 5 | +29% cost: $0.0033 → $0.0042 per question | `EVALS.md` E32; `DECISIONS.md` D30 | same |
| 5 | +3.2x: 3.02 → 9.76 q/s at 96 users, paid APIs faked | `EVALS.md` E33 → E34; `DECISIONS.md` D31 | API-mocked |
| 6 | One trace per question, a span per stage, every Claude call a generation with tokens and cost | `docs/observability.md`; `DECISIONS.md` D37 | – |
| 6 | 563 tests | `uv run pytest --collect-only`, 2026-12-28 | – |
| 6 | pass^5 suite: 212 of 300 dev questions correct in all 5 runs, gate 0.931 | `EVALS.md` E25 | dev |

The benchmark data is synthetic: language models wrote the documents.
