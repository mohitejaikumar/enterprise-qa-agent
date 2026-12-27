# Plan

**Current phase:** done. Phase 4 closed without deploying (D32): the goal was to build it correctly and learn from measuring it.
**Next gate:** none. D33 (permissions) chosen and switched on, 2026-12-27 (E48).
**Phase 3 baseline:** E17 (correctness 0.810, faithfulness 0.910, citation precision 0.977, citation recall 0.812). With D's quotes: 90.2% of cited sentences fully quoted (E21).

**Goal:** Beat our own BM25 baseline on document recall by at least 10 points, reach at least 90% citation precision with a human-checked judge, and measure P95/P99 latency under load. See `DECISIONS.md` D8; deployment was dropped in D32.
**Budget caps:** $25 Anthropic, $15 OpenAI. See `scripts/estimate_budget.py`.

## Phase 0: Data, baseline and eval harness
- [x] Project setup: uv, config file, spend ledger that stops before either cap
- [x] `DATA.md`: sources, lengths, question types, 10 example questions
- [x] Freeze the 300/200 split, the 50K subset and the 40 hidden-evidence questions
- [x] Retrieval metrics, then BM25 on the full corpus. **Check:** document recall@10 close to the paper's 68.4%
- [x] 20-question pilot to replace the token assumptions in the budget
- [x] **Gate A:** our own judge (D15), run on gpt-6-luna (D17)
- [x] BM25 top-5 baseline with answers, logged in `EVALS.md` (E5)
- [x] Baseline on the 200 test questions (E6)
- [x] Five interview questions, `README.md`, `RESUME.md`

## Phase 1: Ingestion
- [x] Parsers for the nine sources, with metadata from the original JSON
- [x] **Gate B:** chunking, including "no chunking" as an option. `blocks-400` with titles (D20)
- [x] **Gate C:** embedding model. voyage-4-lite (D21)
- [x] **Gate D:** vector store. OpenSearch k-NN, HNSW fp16, ef_search 400 (D22)
- [x] Test run (E12), five interview questions (`docs/interview-phase-1.md`), `README.md`, `RESUME.md`

## Phase 2: Retrieval
- [x] Keyword, semantic, hybrid, hybrid + reranker (E12, E13). Query rewriting moved to Phase 3, for multi-part questions
- [x] `extra_blocks` (action items, commits) in searchable text, as their own row (E14, D24)
- [x] Metadata header in BM25 and the reranker (E15, D25). Hard filters move to Phase 4 with permissions; recency to Phase 3 (dates shown to the answering model)
- [x] **Gate E:** retrieval stack. Plain RRF, then rerank-3-lite on the top 100 (D23)
- [x] Final stack on the test split: recall@10 0.955, MRR 0.954 on the 50K subset (E16)
- [x] Five interview questions (`docs/interview-phase-2.md`), `README.md`, `RESUME.md`
- Full-corpus run moved to before deployment (D26)

## Phase 3: Answers with enforced citations
- [x] Baseline: Phase 2 stack, 5,000-token chunk context, prompt-only citations (E17)
- [x] Chunk ids in context, a citation and quote per sentence (E18-E21). A second call attaches the quotes (D); a citation without a passing quote is flagged as having no snippet
- [x] Recency for conflicting documents: skipped by the owner (2026-12-24). The versions route, with dates shown, had no measurable effect (E28)
- [x] "I don't know" behaviour: false refusals against hallucinations. Hidden-evidence: 25 of 40 refuse, 4 wrong; two prompt rules did not help, E17 prompt kept (E22-E24, D28)
- [x] **Gate F:** citation enforcement. Plain answer first, then quotes from a second call (A+D, D27)
- [x] Near matches: S2 checks the context before the answer, and lists candidates when several things fit. Hidden-evidence wrong answers fall by 45-50%, false refusals unchanged, correctness −1.0 (E26-E28, D29)
- [x] Chunk-level metrics: false refusals from context recall, and context precision from a chunk judge. 77.6% of answer facts shown against 93.4% of gold documents (E29)
- [x] Test run: A+D + S2 + candidates on the 200 test questions: correctness 0.815, citation precision 0.943, faithfulness 0.869 (E30). README, RESUME
- [x] Five interview questions, model answers written (`docs/interview-phase-3.md`)
- [x] Answer regression suite: 212 dev questions pass^5, bar 0.931 (E25, `answer_suite`). Spec was: dev questions that pass 5 out of 5 runs (pass^5), copied, not moved, from the dev set. Judged on the suite's pass rate, not on single failures. Run by hand before large changes, not on every push, because each run costs money

## Phase 4: The app and latency (not deployed, D32)
- [x] Full-corpus gate (D26): the owner chose to serve the 50K subset with the gap stated, with no full run (2026-12-25)
- [x] Full-corpus run after all (D26, 2026-12-27): the chosen stack on all 511,962 documents, test recall@10 0.835 (BM25 0.714), correctness 0.665 (E6 0.580) (E37)
- [x] Full-corpus follow-ups on dev (2026-12-27): query rewriting (E38), metadata in the answer blocks (E39, no effect), rerank depth 300 alone and with rewriting (E40: recall@10 +0.065, facts in 5,000 +0.068)
- [x] **Gate (D34):** query rewriting + rerank depth 300 adopted by the owner; test run E42: recall@10 0.874, correctness 0.705 (E6 0.580)
- [x] ~~Load test the D34 stack~~: owner keeps RESUME bullet 4 as labelled (stack before D34), 2026-12-27
- [x] Wrong dev answers by cause (E43): 39 of 80 had the answer in the context; retrieval leaves 32
- [x] HyDE for the k-NN half, owner's design (E44): no gold documents gained in the fused top 300 (+0.004), so not reranked; prompt v1 refused on 154 of 300
- [x] HyDE dropped by the owner (D35)
- [x] Larger answer model (E45): Sonnet 5.6 correctness +0.018 (−0.014 to +0.050), completeness +0.043, 19x the answer cost; not adopted unless the owner decides otherwise
- [x] Commit rule for conflicts (E46): normal correctness +0.032 (+0.000 to +0.067) but hidden wrong full answers 64 against 40 / 51: fails the rule set before the run; not adopted
- [x] Correctness work stops at the hedging trade-off (D36); README Known limits
- [x] Owner labelled 30 hedged dev answers (E47): judge agrees on 24 of 30; 5 false rejects, 1 false accept; correctness about +1 point by the owner's reading
- [x] FastAPI backend, web UI with clickable citations, streaming; snippets arrive after the answer (D27), long answers split across parallel quote calls (`pipeline.py`, `server.py`, `web/index.html`). Smoke run, 3 dev questions: first token P50 8.0 s, answer 9.0 s, end to end 11.1 s, $0.003 each
- [x] Load test (E31): step load, usable capacity 8 users (0.69 questions/s), stopped on ttft P99 14.0 s at 12 users with no resource saturated (`docs/capacity.md`)
- [x] **Gate G, latency budget (D30):** A3, with S2 and both answers started together. E32: every step to 24 users passed, ttft P99 7.7-9.9 s, 2.56 questions/s, $0.0042 per question
- [x] Async request path (D31): E34, our server alone scales linearly to 16.3 questions/s with the paid APIs faked; E35, real Anthropic matches the fakes up to 7.53 questions/s in 30 s bursts
- [x] Capacity estimate for 10,000 users × 10 questions a day (`docs/capacity-and-scale.md`)
- [x] **Gate G, host:** not deployed, by the owner's choice (D32, 2026-12-26)
- [x] Web UI: a chat layout with a conversation sidebar (kept in the browser), streamed answers, citation chips and a source panel (`web/index.html`)
- [x] Permissions: built as a demo and measured for $0 (E36, `docs/permissions.md`): ACL per document, both searches filtered before ranking, 0 leaks. **D33 chosen and switched on (owner, 2026-12-27):** filtered k-NN at ef 1600, exact below 20,000 permitted chunks; recall@300 0.95-1.00, 0 leaks (E48). Full corpus too (E49, 2026-12-28): ACL in the vector index, 0 leaks in 846 pairs and 390 attacks, recall@300 0.98-1.00; filtered k-NN 330 ms P50, 3.4 s P99

Every phase ends with a test-set run, five interview questions, and an updated `RESUME.md`.
