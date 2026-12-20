# Plan

**Current phase:** 0, data, baseline and eval harness
**Next gate:** A, second half: which judge model. Labels done (E2); luna misses 37% of planted citation errors (E3), so the citation prompt comes first

**Goal:** Beat our own BM25 baseline on document recall by at least 10 points, reach at least 90% citation precision with a human-checked judge, and deploy with measured P95/P99 latency. See `DECISIONS.md` D8.
**Budget caps:** $25 Anthropic, $15 OpenAI. See `scripts/estimate_budget.py`.

## Phase 0: Data, baseline and eval harness
- [x] Project setup: uv, config file, spend ledger that stops before either cap
- [x] `DATA.md`: sources, lengths, question types, 10 example questions
- [x] Freeze the 300/200 split, the 50K subset and the 40 hidden-evidence questions
- [x] Retrieval metrics, then BM25 on the full corpus. **Check:** document recall@10 close to the paper's 68.4%
- [x] 20-question pilot to replace the token assumptions in the budget
- [ ] **Gate A:** our own judge is built (D15). Owner labels 30 answers, which picks the judge model
- [ ] BM25 top-5 baseline with answers, logged in `EVALS.md`

## Phase 1: Ingestion
- [ ] Parsers for the nine sources, with metadata from the original JSON
- [ ] **Gate B:** chunking, including "no chunking" as an option
- [ ] **Gate C:** embedding model
- [ ] **Gate D:** vector store

## Phase 2: Retrieval
- [ ] Keyword, semantic, hybrid, hybrid + reranker; query rewriting if time allows
- [ ] Metadata in searchable text, filters, and recency for conflicting documents
- [ ] **Gate E:** retrieval stack. Winner re-run on the full corpus

## Phase 3: Answers with enforced citations
- [ ] Chunk ids in context, a citation and quote per sentence, unsupported sentences flagged
- [ ] "I don't know" behaviour: false refusals against hallucinations
- [ ] **Gate F:** citation enforcement
- [ ] Answer regression suite: dev questions that pass 5 out of 5 runs (pass^5), copied, not moved, from the dev set. Judged on the suite's pass rate, not on single failures. Run by hand before large changes, not on every push, because each run costs money

## Phase 4: Deploy and measure latency
- [ ] FastAPI backend, web UI with clickable citations, streaming
- [ ] Load test: P50/P95/P99 per stage and time to first token
- [ ] **Gate G:** latency budget. Choose a host
- [ ] Permissions: build a demo or write it up (open)

Every phase ends with a test-set run, five interview questions, and an updated `RESUME.md`.
