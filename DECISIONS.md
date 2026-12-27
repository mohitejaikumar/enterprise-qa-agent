# Decisions

One entry per decision: context, options, evidence, choice, consequences.
Gates A-G are open until eval numbers exist.

## D1. Project headline: trustworthy citations (2026-12-18)
- **Context:** At least 25 public repos already use EnterpriseRAG-Bench.
- **Options:** benchmark score; trustworthy citations; production latency and ops.
- **Choice:** Trustworthy citations (validated judge, measured citation precision and recall), supported by latency work.
- **Consequences:** The official metrics do not score citations, so we build and validate those ourselves.

## D2. Corpus scale: subset for experiments, full corpus for the winner (2026-12-18)
- **Evidence:** 511,962 documents, ~616M tokens (characters / 4). One full embedding pass is ~$12 (text-embedding-3-small) or ~$80 (3-large).
- **Choice:** ~50K-document subset: every gold document plus distractors sampled in proportion to source. BM25 runs on both sizes.
- **Consequences:** Recall falls as the corpus grows (paper, section 6.2), so subset scores are optimistic and must be labelled.

## D3. Support all nine sources (2026-12-18)
- **Choice:** Careful parsers for Slack, Gmail, Jira/Linear and Confluence; simpler ones for Drive, HubSpot, Fireflies and GitHub.

## D4. Split: 300 dev / 200 test (2026-12-18)
- **Context:** The dataset ships one 500-question split.
- **Choice:** Stratified by question type, frozen as committed ID lists. Test runs only at phase ends and never informs a choice.
- **Consequences:** A 70% score has a margin of about +/-5 points on dev and +/-6 on test. Report confidence intervals and paired comparisons.

## D5. Report official metrics and our own (2026-12-18)
- **Choice:** Official: correctness, completeness, document recall, invalid extra documents. Ours: faithfulness, citation precision/recall, MRR/nDCG. Report k=5 and k=10.

## D6. Anthropic answers, OpenAI judges (2026-12-18)
- **Why:** A judge tends to favour its own model family. Exact models are chosen at Gates A and F.

## D7. A citation is a chunk plus an exact quote (2026-12-18)
- **Choice:** Clicking opens our document page with the quote highlighted, labelled with the native ID where one exists.
- **Consequences:** A quote that is not in the chunk word for word makes the citation invalid. Enforcement is Gate F.

## D8. Goal: beat our own baseline, use the paper as an outside check (2026-12-18)
- **Why:** The paper's correctness scores depend on GPT-5.4 writing the answers, so ours do not compare directly. Document recall does.
- **Choice, in order:** (1) reproduce the paper's BM25 document recall (68.4% at k=10); (2) at least +10 points of document recall over our BM25 on the full corpus; (3) at least 90% citation precision with a human-checked judge; (4) deployed app with measured P95/P99. Target 4 changed in D32: P95/P99 measured under load on one laptop, no deployment.
- **Consequences:** Targets 2 and 3 are provisional until Phase 0 numbers exist.

## D9. Budget: hard caps of $25 Anthropic and $15 OpenAI (2026-12-18)
- **Evidence:** `scripts/estimate_budget.py`. Token counts are assumptions until a 20-question pilot.
- **Consequences:** OpenAI is the tight side. GPT-5.4 judges only the baseline and final runs, on the 200 test questions. Retrieval experiments use free local models wherever possible.

## D10. Metadata comes from the repo's original JSON files (2026-12-18)
- **Evidence:** The Hugging Face and zip exports keep only title and content. The JSON files hold authors, dates, channels, assignees and participants; checked on one file per source.
- **Choice:** Use metadata for filters and citations. Run BM25 on title + content only to match the paper, then test metadata in the searchable text as its own row.

## D11. Gate A uses 30 answers hand-labelled by the owner (2026-12-18)
- **Choice:** Labelled before seeing the judge's verdict, deliberately including likely failures. Labels cover answer correctness and whether each citation supports its sentence.
- **Consequences:** 30 is thin: 27/30 agreement has a 95% interval of 74-97%. Report the interval.

## D12. 40 extra hidden-evidence questions (2026-12-18)
- **Choice:** Take answerable dev questions, hide their gold documents from search, and expect "I don't know". Reported separately from the 20 official unanswerable questions.
- **Consequences:** A near-duplicate document may still hold the answer, so failures need a manual look.

## D13. Public demo searches the 50K subset (2026-12-18; no public demo after D32)
- **Choice:** The app states its corpus size. Example questions are cached; live questions are limited per visitor, with a daily cap of 100 (~$0.14/day at estimated Haiku prices).

## D14. Git (2026-12-18)
- **Choice:** Signed commits, committed locally at each meaningful step, pushed only on the owner's word. Planned as a public repo without the dataset or keys.

## D15. Gate A: our own judge, not a framework (2026-12-18)
- **Question:** What decides whether an answer is correct, supported by its sources and properly cited?
- **Options:** Our own judge reusing the benchmark's published prompts; RAGAS; DeepEval; TruLens.
- **Evidence:** Source code review. RAGAS divides by the verdicts returned, so a skipped claim raises the score. DeepEval passes "borderline" claims by default. None of the three scores each citation separately, and we found no OpenAI Batch support in them.
- **Choice:** Our own judge. Benchmark prompts for correctness and completeness, our own for faithfulness and citations.
- **Consequences:** We own its bugs, so it needs tests. A failed judge call is reported as an error, never counted as a score. The judge model was chosen later, in D17.

## D16. Which judge models were compared (2026-12-18, written down 2026-12-20)
- **How it was decided:** Picked by the coding agent from OpenAI's price list while planning the budget, and not put to the owner as a gate at the time.
- **Choice:** One model per price level, all from OpenAI because of D6. Prices are per million tokens, input / output.
  - `gpt-5.4` ($2.50 / $15): the judge that the benchmark's paper used, so it is the reference. The paper ran it at medium effort, we ran it at low.
  - `gpt-6-luna` ($0.10 / $0.50): the cheapest on the list. The only one of the three that fits about ten dev runs under the $15 cap.
  - `gpt-6.1-terra` ($1 / $5): in between, in case the cheapest failed and the reference was too expensive.
- **Not compared:** `gpt-6.2-sol` ($2 / $10), `gpt-5.4-mini` ($0.75 / $4.50), the Astra models ($8 and up), open models, and non-OpenAI judges. No quality test was run to rule them out.
- **Consequences:** We can say that a chosen judge is good enough for our checks (E2 to E4), not that it is the best one available.

## D17. Gate A: gpt-6-luna judges the development runs (2026-12-20)
- **Question:** Which model scores the roughly ten dev runs that every later gate will rely on?
- **Options and evidence:** Cost is for 300 answers by batch; live costs double.

  | | gpt-6-luna | gpt-6.1-terra | gpt-5.4 |
  | --- | --- | --- | --- |
  | Cost | $0.34 | $3.43 | $8.97 |
  | Correctness, agrees with the owner (E2) | 27/30 | 26/30 | 28/30 |
  | Planted citation errors caught, old prompt (E3) | 29/46 | 41/46 | 44/46 |
  | Planted citation errors caught, clearer prompt, fresh set (E4) | 47/50 | not run | not run |

- **Choice:** gpt-6-luna with the clearer citation prompt, for all dev runs and all metrics. GPT-5.4 also scores correctness and completeness on the baseline and final test runs (D9).
- **Why:** It is level with the others on correctness, it passed the citation test that was fixed beforehand, and it is the only one that fits the budget.
- **Consequences:** Faithfulness reads somewhat low, because luna is too strict there, and it must be reported with that note. If the judge or a prompt changes, earlier runs have to be judged again before comparing.

## D18. GPT-5.4 scores the baseline and final runs at low effort (2026-12-20)
- **Options:** low, or medium as in the paper.
- **Choice:** Low. It is what was checked against the owner's labels (E2), and it costs less.
- **Consequences:** Our correctness is not measured exactly as in the paper. The answers come from another model anyway (D8).

## D19. One rule-based parser per source (2026-12-20)
- **Question:** How do we turn nine kinds of records into text with authors, dates and headings?
- **How it was decided:** The coding agent built it before presenting it as a gate, then showed the options. The owner approved it afterwards.
- **Options:** No parsing (title + content as one text); one generic parser for all; rules written per source; an LLM that parses each document (about $185 by batch with Claude Haiku 5.5, over the $25 cap).
- **Evidence:** 0 of 511,962 records failed. Words lost against the searchable text: 0.85% in Gmail (mostly From/Date/Sent labels), under 0.1% elsewhere. Fresh readers checked about 25 documents per source: 0 to 3 were split wrongly, and no author was wrong.
- **Choice:** Rules per source.
- **Consequences:** Free and repeatable, and a citation can point at one message or comment. A new source needs a new parser, and a record with an unknown shape falls back to fewer, larger blocks.

## D20. Gate B: chunks of whole messages and sections, up to 400 tokens, title in front (2026-12-21)
- **Question:** How are documents cut into the pieces that search returns and answers cite?
- **Options:** Fixed 400-token windows with 60 tokens of overlap; whole blocks joined up to 400 tokens (`blocks-400`); cuts where the topic changes (`semantic-400`); whole documents; smaller chunks (200, or 128 searched with 400-token parents).
- **Evidence:** E7 and E8, $0. Fixed, blocks and semantic tie (fused recall@10 0.811 / 0.788 / 0.790, intervals about ±3 points). Whole documents lose on answer words in a 5,000-token budget (-6.8 points), also with a model that reads them whole (E8). Chunks of 128 lose 5.5 points of recall@10. Dropping the title loses 5.6 points of answer words.
- **Choice:** `blocks-400` with the title in front, chosen by the owner on the coding agent's recommendation.
- **Why:** The numbers tie, so the choice rests on citations (D1, D7): every chunk starts at a message or section boundary and keeps its author, time and headings. Semantic needs an extra embedding pass and can still cut inside a message.
- **Consequences:** Chunks follow the parsers, so a parser bug changes chunks. The 400-token size comes from bge-small's 512-token input; Gate C may allow larger chunks, to be measured then.

## D21. Gate C: voyage-4-lite embeds chunks and questions (2026-12-21)
- **Question:** Which model turns chunks and questions into vectors? It sets how much meaning-based search adds to keyword search, the cost of embedding 512K documents, and a step in every query's latency.
- **Options:** (E9, 8,000-document sample, `blocks-400`, 282 dev questions)

| Model | Kind | Dims | Dense recall@10 | Fused recall@10 | Fused answer words in 5,000 | Query P50 | Full corpus (~670M tokens) |
|---|---|---:|---:|---:|---:|---:|---|
| bge-small | local, 33M params | 384 | 0.734 | 0.882 | 0.853 | 6 ms | $0, ~4 h on the laptop |
| harrier-0.6b | local, open (MIT) | 1024 | 0.829 | 0.920 | 0.882 | 22 ms | $0, ~49 h on the laptop |
| OpenAI 3-small | API | 1536 | 0.847 | 0.919 | 0.893 | 531 ms | ~$13, over the $15 cap with what is spent |
| **voyage-4-lite** | API | 1024 | **0.904** | **0.952** | 0.913 | 353 ms | **~$10** after 200M free tokens |
| voyage-4 | API | 1024 | 0.923 | 0.948 | 0.924 | 328 ms | ~$33 |

- **Evidence:** E9, $0 (Voyage within free tokens, OpenAI $0.39). voyage-4 against lite: dense recall@10 +0.019 (+0.001 to +0.039), fused recall@10 -0.004 (-0.016 to +0.008), fused answer words +0.011 (+0.004 to +0.021). voyage-4 against harrier: fused recall@10 +0.028 (+0.009 to +0.051). 800-token chunks helped no model, so D20 stands.
- **Choice:** voyage-4-lite, chosen by the owner on the coding agent's recommendation.
- **Why:** We will search with keywords and meaning fused (Phase 2), and there lite ties voyage-4 on recall and trails it by one point of answer words, at a third of the price. It beats the free models by 3 points of fused recall, more than the intervals allow for. It is about as fast as voyage-4 per query.
- **Trade-offs accepted:**
  - About 350 ms per question for a network call, against about 20 ms for a local model. Gate G may cache question vectors or move to a local model if this dominates P95.
  - Every document and question goes to Voyage. A company with strict data rules would host the open harrier model instead, measured in E9 at 3 points lower.
  - Vectors only work with the model that made them: changing models means embedding everything again.
  - Free tokens run out on the full corpus: about $10 at $0.02 per million, to be approved before Phase 2's full run.
  - voyage-4 is better used alone (+2 points dense recall), so if fusion is dropped later this choice is worth revisiting.
- **Consequences:** Gate D stores 1024-number vectors (~850 MB for the 208K chunks of 50K documents in float32). The 50K run is logged in E10 and checked against bge-small in E7.

## D22. Gate D: OpenSearch k-NN holds the vectors, HNSW in fp16 (2026-12-22)
- **Question:** Where do the chunk vectors live, and how are they searched? It sets query latency, memory on a small host, how filters by source or date behave, and how many services we run.
- **Options:** (E11, 207,927 voyage-4-lite vectors, 282 dev questions, HNSW M=16, ef_construction=128)

| Store | Overlap@10, no filter | P95, no filter | Overlap@10 / P95, one source | Graph in memory | BM25 in the same store | Services to run |
|---|---:|---:|---|---:|---|---:|
| exact search (numpy) | 1.000 | 6.5 ms | 1.000 / 15.4 ms | 850 MB, all vectors | no | 1 + BM25 |
| **OpenSearch fp16, ef_search 400** | 0.995 | 9.7 ms | **0.988 / 10.2 ms** | 436 MB | yes, already used | **1** |
| pgvector fp16 (`halfvec`), ef_search 400 | 0.995 | 10.9 ms | 0.998 / 102.7 ms | 541 MB | no (Postgres text search is not BM25) | 2 |
| Qdrant, LanceDB | not measured | | | | partly | 2 |

- **Evidence:** E11, $0. Without filters the two stores tie in fp16. fp16 changes no metric against fp32 and halves the graph. ef_search 400 against 200: overlap@10 +0.010, fused recall@10 0.857 against 0.847 (exact 0.859), P95 +0.8 ms. With a one-source filter pgvector needs ef_search 400 to match OpenSearch and is then 10 times slower at P95.
- **Choice:** OpenSearch k-NN with faiss HNSW, fp16 (`encoder sq`, 16 bits), M=16, ef_construction=128, ef_search=400, chosen by the owner on the coding agent's recommendation.
- **Why:** BM25 already runs in OpenSearch, so keyword and meaning search, filters and fusion live in one service and one query. It keeps recall under filters (it filters while walking the graph), which Phase 2's source and date filters and Phase 4's permission filters need.
- **Not tuned:** M and ef_construction are the defaults (16) or just above them (128 against 100 and 64). They were not swept, because ef_search 400 already matches exact search within 0.002 of fused recall. Raising them means a rebuild of about 4 minutes on the subset.
- **Trade-offs accepted:**
  - OpenSearch is a JVM with a 2 GB heap; it was once killed for memory in Docker's 8 GB. A cheap host must give it about 3 GB plus the graph.
  - Loading through JSON bulk is 13 times slower than Postgres's binary COPY (258 s against 19 s for the subset), and the force-merge takes about 4 minutes. On the full corpus (about 2.1M chunks, about 4.4 GB of fp16 graph) loading is estimated at about 45 minutes; not measured.
  - Approximate search loses a chunk now and then: in 4 dev questions exact search ranked a gold chunk first and HNSW's top 100 missed it (E11, at ef_search 200). Of the three listed there, fusion with BM25 still finds the document in two; `qst_0145` loses it.
- **Consequences:** Gate E fuses inside OpenSearch or in Python on two OpenSearch queries; to be decided there. The Postgres container and the `chunks` table are kept only to reproduce E11.

## D23. Gate E: plain RRF, then Voyage rerank-3-lite on the fused top 100 (2026-12-22)
- **Question:** What sits between the two searches and the answering model? It decides which chunks the model reads first, and adds a step to every question's latency.
- **Options:** (E13, dev, 282 questions, 50K subset, starting from E12's fused list)

| Option | Recall@10 | MRR | Facts in 5,000 | Added P50 / P99 | $ per 1,000 questions |
|---|---:|---:|---:|---:|---:|
| Fused only (plain RRF) | 0.864 | 0.775 | 0.853 | 0 | 0 |
| Weighted RRF, cross-validated | 0.844 | 0.773 | 0.824 | 0 | 0 |
| **+ rerank-3-lite, top 100** | **0.934** | **0.927** | **0.905** | 632 ms / 2.1 s | 0.73 |
| + rerank-3-lite, top 50 | 0.915 | 0.918 | 0.891 | 601 ms / 1.7 s | 0.37 |
| + rerank-3, top 50 | 0.909 | 0.919 | 0.889 | 814 ms / 3.5 s | 0.92 |
| + Qwen3-Reranker-0.6B, top 50 (laptop) | 0.901 | 0.792 | 0.875 | 5.5 s / 7.1 s | 0 |
| + bge-reranker-v2-m3, top 50 (laptop) | 0.895 | 0.830 | 0.862 | 3.5 s / 4.8 s | 0 |
| Query rewriting / multi-query | not run | | | | |

- **Evidence:** E13, $0 (20.8M Voyage free tokens). rerank-3-lite top 100 against fused: recall@10 +0.070 (+0.040 to +0.104), MRR +0.151 (+0.116 to +0.189), facts in 5,000 +0.052 (+0.031 to +0.074). Semantic questions 0.680 to 0.893. Weighted fusion lost on held-out folds (recall@10 −0.020), and the folds chose four different weights.
- **Choice:** keep plain RRF (k=60, equal weights) and rerank the fused top 100 chunks with Voyage `rerank-3-lite`, chosen by the owner on the coding agent's recommendation.
- **Why:** the best on every metric, and the MRR gain puts the right document first far more often, which is what a top-5 context for answers needs. The larger rerank-3 was not better. The local rerankers were weaker and 6-9 times slower on the laptop.
- **Trade-offs accepted:**
  - About 0.6 s per question at P50 and 2.1 s at P99, from a network call. Gate G may cut the depth to 50 (−1.9 points of recall@10, P99 1.7 s) or cache.
  - A second dependency on Voyage, with chunk text sent to it (as for embeddings, D21). After 200M free tokens it costs about $0.73 per 1,000 questions.
  - It reorders only what search found: recall@100 of the fused list caps it.
  - It pushes some gold documents out of the top 10 (14 dev questions), mostly in multi-part questions where a document answers only one part.
  - The local models' setup was not checked against their cards' own code, so they may be understated.
- **Consequences:** fusion runs in Python on two OpenSearch queries, as measured, which settles the open point in D22. Query rewriting is deferred to Phase 3, aimed at multi-part questions. The stack is re-measured on the full corpus before Phase 3 (needs the ~$10 embedding run, D21). Phase 4 times reranking as its own stage.

## D24. Fields the benchmark does not search are searched too (`blocks-400-extras`) (2026-12-22)
- **Question:** Should text that the benchmark's records leave out of their searchable fields, such as call action items and pull request commits (`extra_blocks`, D19 Minor), be chunked, searched and shown to the answering model?
- **Options:** keep `blocks-400` (only the benchmark's searchable text), or `blocks-400-extras` (the same chunks, with the extra fields appended after each document's normal blocks).
- **Evidence:** E14, $0, dev, after reranking. All 282 questions: recall@10 0.934 for both, MRR 0.927 for both, facts in 5,000 0.904 against 0.906. The 64 questions whose gold documents gain text: facts in 5,000 +0.011 (+0.001 to +0.025); recall unchanged. The subset grows from 207,927 to 209,155 chunks (+0.6%).
- **Choice:** `blocks-400-extras`, chosen by the owner on the coding agent's recommendation.
- **Why:** more of the answer reaches the model at almost no cost, and citations still point to fields of the real document. Finding documents does not change, so the retrieval decisions before this stay valid.
- **Trade-offs accepted:** our search now reads fields that the paper's baselines did not, so from here our numbers compare with our own Phase 0 baseline (D8), not with the paper's setup. The extra fields were named one by one to keep out text about how the benchmark was generated (D19 Minor), but a field we missed could still leak such text.
- **Consequences:** the full-corpus run embeds the extra fields too (about 10M more tokens, about $0.20, estimated). Experiments after this one, starting with metadata, use `blocks-400-extras` as their base. Code and caches keep `blocks-400` as their default name for the earlier runs.

## D25. A metadata header goes into BM25 and the reranker, not the vectors (2026-12-23)
- **Question:** Should each document's metadata (source, author, dates, status, labels, the source's own fields) be searchable, and where?
- **Options:** no header; header in the BM25 index only; header in the BM25 index and in the reranker's input; header in the vectors too.
- **Evidence:** E15, $0, dev, after reranking, base `blocks-400-extras`. Header in BM25 and the reranker against no header: recall@10 0.941 against 0.934, MRR 0.944 against 0.927, facts in 5,000 0.914 against 0.906. Paired 95% intervals: MRR +0.017 (+0.005 to +0.031), facts +0.008 (+0.002 to +0.016), recall@10 +0.007 (−0.001 to +0.017). Header in BM25 only: MRR +0.004. The vectors row was not run, because it needs every chunk embedded again.
- **Choice:** header in BM25 and the reranker, not in the vectors. Chosen by the owner on the coding agent's recommendation.
- **Why:** the header holds exact values: dates, names, ids, source names. BM25 matches exact words, and the reranker reads the header with the question and understands dates and sources. Embeddings capture meaning and blur exact values (two dates a month apart embed almost the same). The reranker already sees the header for the final order, so the vectors could only add candidates that BM25 already reaches.
- **How it works:** every chunk of a document gets the same header, because search works on chunks. The header goes in front of the title and text in the BM25 index, and in front of the text sent to the reranker. The text shown to the answering model and the user is unchanged.
- **Trade-offs accepted:**
  - Reranker input rises 34% (36.7K to 49.2K tokens per question, about $0.98 instead of $0.73 per 1,000 questions after the free tokens). The added latency was not measured.
  - Broad counting questions can lose: `qst_0439` drops a gold page from 6 to outside the top 300, because long headers of other incident documents match "incident" better.
  - The standard analyzer splits a date into "2026", "02" and "18", so a month name in a question never matches the date in BM25. Only the reranker understands it.
  - Headers are up to 1,323 characters (median 102); no length limit beyond 80 characters per field.
  - Not yet measured: putting the header in the vectors.
- **Consequences:**
  - Hard metadata filters (source, date range) are not built in Phase 2. The questions do not ask for them as filters, and the header does this softly. They come in Phase 4, together with permissions, on fields of the same index.
  - Recency for conflicting documents moves to Phase 3: each chunk's date is shown to the answering model. conflicting_info recall@10 is already 1.000 with the header.
  - In deployment, the header, text and metadata live as fields of the search index rather than in cache files.

## D26. The full-corpus run waits until just before deployment (2026-12-23)
- **Question:** When should the chosen stack be measured on all 512K documents instead of the 50K subset?
- **Options:** (A) now, the whole stack: about 600M embedding tokens, about $10 at Voyage beyond the free tokens, plus a larger Docker disk (the vector index is about 12 GB) and tight memory; (B) now, free: chunk-level BM25 with the header on the full corpus, then the reranker, no new vectors; (C) wait until before deployment and decide the spend then.
- **Evidence:** the subset flatters search. Dev BM25 recall@10 is 0.664 over whole documents of the full corpus (E5) and 0.804 over chunks of the subset (E7); part of that gap is chunking, part is ten times fewer distractors, and we have not separated the two. Every test gold document is in the subset, so subset numbers stay comparable with each other. Voyage was not part of the owner's stated budget ($25 Anthropic, $15 OpenAI).
- **Choice:** C, chosen by the owner. The coding agent had recommended B.
- **Why:** no spend now, and Phase 3 can be built on the subset, where every needed document exists.
- **Trade-offs accepted:** Phase 3's choices (context size, citation checks, refusals) are made on optimistic retrieval; with ten times more distractors, more answers will lack their documents, and "I don't know" will be needed more often than the subset shows. The claim "this stack works on 512K documents" cannot be made until the run.
- **Consequences:** the subset stays the base for Phase 3. Before deployment, a gate decides between the full run (A), the free partial run (B), or deploying the subset with the gap stated. README and RESUME label every number with its corpus.
- **Resolved (2026-12-25):** the owner chose to deploy the 50K subset with the gap stated, without a full-corpus run. Every reported number is a subset number. The claim that the stack works on 512K documents is not made. The README says so next to the results.
- **Full run after all (2026-12-27):** with no deployment (D32), the owner approved option A to get full-corpus numbers: about $11 in all, normal Voyage API, not Batch. Results in E37: test recall@10 0.835 (BM25 0.714 on the same corpus), correctness 0.665 (E6 0.580, paired +0.085). The app still serves the subset.

## D27. Gate F: the plain answer first, then a second call attaches exact quotes (A+D) (2026-12-24)
- **Question:** How should the answer's citations be enforced, so the user sees the exact source passage for each sentence without the answers getting worse?
- **Options:**
  - **A1:** the E17 prompt-only answer (block numbers per sentence), plus a fuzzy highlight in the app.
  - **B variants:** the answer is written with a word-for-word quote per citation (structured outputs): B, B2 (completeness rule), B3 (leave to infer), B2 at medium effort, each with and without dropping failed quotes.
  - **C:** an LLM verifier after the answer drops unsupported sentences.
  - **A+D:** the E17 answer unchanged, then a second Haiku call finds a word-for-word quote for each citation.
- **Evidence:** dev, gpt-6-luna live (E17-E21).
  - E17 (A): correctness 0.810, completeness 0.761, faithfulness 0.910.
  - Every B variant lost correctness: B −4, B2 −4, B3 −2.0, B2-medium −2.0. Completeness was below E17 with intervals below zero in all of them. Quoting made answers shorter (93-97 words against 132) and more literal.
  - B2-medium had the best faithfulness (0.943), but answer P95 18.7 s.
  - C's flags matched the judge poorly (precision 0.21, recall 0.36, E18).
  - D: 90.2% of cited sentences got a passing quote for every chunk they cite (95.3% without 2 answers that ran out of tokens), and correctness stays 0.810. Strict citation precision was 0.906 and recall 0.754 (0.942 and 0.796 without those 2 answers). Snippet call P50 1.9 s, P95 13.3 s, $0.27 per 300 answers.
  - The bar, set before the run, was at least 90% of cited sentences fully quoted.
- **Choice:** A+D, chosen by the owner on the coding agent's recommendation.
- **Why:** it is the only option that keeps E17's correctness and completeness and still shows exact snippets. Generating first and citing afterwards lets the model write the answer it would write anyway. Quotes are found for it, not the other way round.
- **Trade-offs accepted:**
  - Faithfulness stays at E17's 0.910. D shows evidence; it does not catch errors. Only 9% of the sentences it left unquoted were judged unsupported.
  - A second call: about $0.0009 per answer and up to 13 s more at P95 before all snippets appear. The answer itself streams as before.
  - 90.2% passed the 90% bar narrowly, after five quote variants were tried on the same dev set, so the test run may land below it.
  - About 1 in 10 cited sentences shows a citation without a snippet. Most are absence statements ("the blocks do not say X") or partial support.
- **Consequences:**
  - The app streams the answer with block-number citations, then fills in snippets when the second call returns. A citation without a passing quote is shown as "no exact passage found", linking to the chunk.
  - Phase 4 splits long answers across parallel quote calls, against the 2 truncated answers and the 13 s tail (Gate G measures it).
  - Faithfulness work moves to the rest of Phase 3: "I don't know" behaviour, recency and query rewriting.
  - The B and C code stays for comparison; the B styles are not used in the app.

## D28. "I don't know": keep the E17 prompt; wrong answers from near matches are a known limit (2026-12-24)
- **Question:** Should the prompt check that the blocks are about the exact company, incident or product asked about, so the model declines on near matches instead of answering from them?
- **Options:** A, the E17 prompt; B, a near-match check that allows naming the closest match; B-strict, the same check, with near matches sent to the marker.
- **Evidence:** the 40 hidden-evidence dev questions (D12), gold documents taken out of the ranking (E22-E24).
  - E17 prompt: 25 clean refusals, 9 partial, 4 wrong full answers.
  - B: 19, 16, 4.
  - B-strict: 21, 14, 4.
  - Normal dev with the E17 prompt: 9 false refusals of 288 (3.1%), and 0 of 12 unanswerable questions answered wrongly.
  - Each rule needed wrong answers below 4 to go on to the dev check. Neither got there. The 4 wrong answers changed from run to run, with 7 questions involved, and 6-10 questions flipped between refusing and answering across runs.
- **Choice:** A, by the rule the owner agreed before E24: if B-strict fails, keep the E17 prompt.
- **Why:** neither rule lowered wrong answers beyond run-to-run noise, and both lowered clean refusals. B-strict also refused a near-duplicate that held the right answer (`qst_0033`). A prompt is the wrong lever at this model and effort.
- **Trade-offs accepted:**
  - About 1 in 10 questions whose documents search cannot find gets a confident answer about a similar company or incident.
  - On the full corpus (D26), more questions will lack their documents, so this will happen more often there than on the subset.
- **Consequences:**
  - The README states the limit with the E22 numbers.
  - Levers not tried: the reranker's top score as a "nothing relevant" signal, effort medium, and showing the question's named entities next to the blocks. These are candidates for Gate G or later work, not Phase 3.
  - The 300 dev answers with B (E23) were generated but not judged.
  - Re-checked on all 282 answerable dev questions (E26), after the owner asked to solve it. The two baseline runs gave 9.2% and 14.2% wrong full answers. The conditions verifier V cut them only 15% and doubled false refusals (9 → 19), and effort medium did not change them. The E17 prompt stays.
  - A sufficiency check before the answer (E27) did the same: −13-15% wrong answers, false refusals 9 → 17. 22 of 26 wrong answers came from contexts it did not call insufficient, so what is left is mostly near duplicates that match the question's description, which no check of question and context can separate from the real document. In the app, the citation and snippet let the reader see which document the answer came from.
  - D27's quote call stays on top of the E17 answer.
  - Partly replaced by D29: routes chosen before the answer act on the conflicts S finds.

## D29. Near matches: a sufficiency check before the answer, and a list of candidates when several things fit (2026-12-24)
- **Question:** Use the verdict of a check that runs before the answer (S2) to choose how the answer is written. When several different things fit the question, should the answer list them instead of picking one?
- **Options:** the E17 answer alone (D28). Or S2 with any mix of four routes: list candidates; add the matched document's unseen chunks (partial); show dates for versions; abstain when nothing matches.
- **Evidence (E28):** 282 hidden-evidence dev questions, two baseline runs, and 300 normal dev questions. Every route was scored alone and in every combination.
  - **Candidates alone:** wrong full answers 26 → 13 and 40 → 22, about −45-50% (paired intervals −7.4 to −2.1 and −9.6 to −3.5 points). False refusals unchanged at 9 (3 at the chunk level, E29). Correctness 0.810 → 0.800 (−2.7 to +0.7).
  - Abstaining on "insufficient" added false refusals (9 → 13), as with V and S. Partial rescued 3 refusals but lost 4 other answers. Versions had no measurable effect.
  - The rule set before the run, at most +5 false refusals and −1 correctness point, passes for candidates alone, on its edge.
- **Choice:** S2 followed by the candidates route. Every other verdict keeps the plain E17 answer.
- **Why:** it is the first change in E22-E28 to cut confident wrong answers by more than rerun noise without adding refusals. It turns a confident pick into a list the reader can check against the citations, which suits enterprise search, where the user knows which customer they meant.
- **Trade-offs accepted:**
  - About 1 correctness point. Where one candidate was right, the judge does not credit a list (5 answers lost, 2 gained).
  - Time to first token goes up by S2's latency, P50 2.8 s and P95 5.7 s, plus about $0.0012 per question.
  - This is the eighth refusal variant tried on this dev set, and the hidden set is built from it. The Phase 3 test run decides whether it holds.
- **Consequences:**
  - The Phase 3 test run uses S2 + candidates on top of A+D (D27).
  - Gate G must price S2's latency. One option: start the plain answer and S2 together, and switch to the candidates answer only when S2 says candidates (16% of normal dev questions), so the others pay nothing.
  - The partial route (sibling chunks) is kept as code for later, because E29 shows 30% of gold-document chunks shown are irrelevant and 22% of answer facts are missing.
  - D28's limit is narrowed, not removed: 4.6-7.8% wrong full answers on hidden evidence, down from 9.2-14.2%.
  - Test run (E30): no measurable effect on normal test questions (wrong full 9 → 7, correctness −1.5, both intervals across 0). The cost stays within noise; the benefit was measured only on dev hidden evidence.

## D30. Gate G, latency budget: S2 and both answers start together (A3) (2026-12-26)
- **Question:** How do we cut the time to the first token? In E31, the test failed its target (ttft P99 ≤ 12 s, errors ≤ 1%, chosen by the owner) at 12 users, with no resource saturated: the tail came from S2 and the answer running one after the other.
- **Options:**
  - A1: start S2 and the plain answer together, and hold the text until S2 has chosen.
  - A2: show the plain answer at once and replace it when S2 says candidates.
  - A3: start S2, the plain answer and the candidates answer together; show the one S2 chooses and cancel the other.
  - B: drop S2.
  - C: rerank 50 chunks instead of 100.
- **Evidence:**
  - A simulation on E31's stage times gave ttft P50/P95/P99 of 4.9/9.2/11.5 s for A1, 3.7/8.6/11.1 s for A2 and 4.8/7.9/9.2 s for A3, against 6.6/10.9/12.4 s before.
  - A2 shows about 10% of readers an answer S2 would not have chosen.
  - E32 measured A3: every step to 24 users passed, ttft P99 7.7-9.9 s, 2.56 questions per second (E31: 0.69).
- **Choice:** A3 (the owner).
- **Why:**
  - It is the only option that brings P99 well under the target.
  - It keeps D29's protection: no reader ever sees an answer S2 did not choose.
  - The answers are the same prompts and routes as E30, so quality needs no new eval.
- **Trade-offs accepted:**
  - +29% cost per question ($0.0033 → $0.0042), since one answer per question is thrown away.
  - Stage times no longer add up, because S2 and the answer overlap.
  - The cost of a cancelled answer is a lower bound, since thinking tokens not yet counted are missed.
- **Consequences:**
  - The bottleneck is now the quote pool, which only affects the end to end time.
  - The host still has to be chosen, as the rest of Gate G.
  - Two long-process questions hit `max_tokens` (E31, E32); that is a quality item, not a latency one.

## D31. The request path is async (2026-12-26)
- **Question:** How do we remove the server limit E33 found? It was about 3.1 questions per second, because the sync generator took one turn on a thread from a pool of 40 for each streamed event.
- **Options:**
  1. Join the text pieces into about 100 ms events.
  2. Larger pools.
  3. 1 and 2 together.
  4. An async request path (AsyncAnthropic, async Voyage and OpenSearch clients, tasks for A3).
- **Evidence:** E33 found the limit, and the FastAPI source showed one `run_sync` per event. After the rewrite, E34 grew linearly to 16.3 questions per second at 160 users, with the first token and end to end unchanged.
- **Choice:** the async path (the owner), over the smaller fix of joining events and growing the pools.
- **Why:**
  - It removes the cause: a request waiting on an API holds nothing.
  - A cancel now closes the stream at once.
  - The eval code keeps the blocking clients, so no evaluated number changes.
- **Trade-offs accepted:**
  - There are two client paths to keep in step: blocking for evals, async for the app. Voyage's body and parsing are shared to limit drift.
  - The cost of a cancelled answer is still a lower bound.
- **Consequences:** the bottleneck is now the paid APIs' limits (Anthropic input tokens, Voyage tier), then OpenSearch on a shared machine.

## D32. Not deployed: the project ends at a measured local build (2026-12-26)
- **Question:** Where should the app be hosted (the second half of Gate G)?
- **Options:** (A) one DigitalOcean VM with docker compose, $24-48 a month; (B) Fly.io, two machines, about $40 a month; (C) Render, about $112 a month; (D) laptop + tunnel, $0; (E) no deployment.
- **Evidence:** the app needs about 4-4.5 GB (app 1.45 GB measured, OpenSearch heap 1-2 GB, k-NN graph about 0.44 GB). A public URL also needs a spend guard: about 650 questions of free Voyage rerank tokens and about $6.7 of Anthropic budget remain.
- **Choice:** E, by the owner. The aim was to build the system correctly and learn from measuring it, not to run a public service.
- **Consequences:**
  - The "deployed URL" item in the brief is dropped. P95/P99 come from the laptop load tests (E31-E35), not from a host.
  - The host's numbers (shared vCPU, network distance to the APIs) stay unknown, and the docs say so.
  - D13's public demo and its daily cap are not built.
  - The UI was rebuilt as a local chat app instead (Minor).

## D33. Permissions: filter both searches by an ACL before ranking (2026-12-26; chosen 2026-12-27)
- **Question:** How should per-user permissions change retrieval, so that no user sees, and no model reads, a chunk that user may not open? This answers the brief's "how would ACLs change the retrieval design in a real company?", and it decides which chunks reach Voyage and Anthropic.
- **Options:**

| Option | Cost | Latency | Leak risk | Recall for narrow access | Complexity |
| --- | --- | --- | --- | --- | --- |
| A. Post-filter: search everything, drop forbidden chunks from the top k | none | none | low if dropped before the reranker | poor: k shrinks, often to 0 | low |
| B. Pre-filter on an `acl` keyword field in both indices | one field; reindex a document's chunks when its sharing changes | about 0 for BM25 (measured) | low; stale until that reindex | full | medium |
| C. Per-tenant or per-group indices | many indices and graphs; shared documents stored once per group | one query per index plus a merge; BM25 scores not comparable across indices | lowest between tenants | full | high |
| D. Document-level security in the engine (OpenSearch Security) | the security plugin, users and roles in the engine | like B | lowest: the app cannot forget the filter | full, if k-NN honours it (not verified) | high |
| E. Check again at answer and citation time (with any of the above) | an API call per shown document | +1 round trip | catches staleness for what is shown | none by itself | low to medium |

- **Evidence (E36, dev, $0):** 0 leaks in 846 (question, user) pairs and 294 attacks; a private chunk's own text and vector, asked by an outsider, ranked first unfiltered 200 of 200 times and never appeared filtered. Post-filtering left a one-group guest with no chunks at all in 60% of pairs, while pre-filtering returned every chunk the guest could match. For broad users document recall was nearly the same either way (gold@100 0.975 against 0.974), but the reranker got under 100 candidates in 12-28% of pairs. Filtered HNSW at ef_search 400 had recall@300 against exact search of 0.837-0.864 (unfiltered 0.954). ef_search 1600 restores 0.948-0.972. The `terms acl` filter cost nothing on BM25 (29 against 30 ms P50).
- **Recommendation (the coding agent's, for the owner to decide):** B with E's check on what is shown. Concretely:
  1. Put `acl` on every chunk in both indices.
  2. Filter BM25 and k-NN inside the query; groups are expanded at query time.
  3. Run a fail-closed check of every fused chunk, and the same check on the document endpoint.
  4. Use ef_search 1600 for filtered k-NN queries only.
  5. In a real deployment, add a live check of the cited documents against the source systems.

  C becomes right for many separate customers; D once its k-NN behaviour is verified.
- **What is built (a demo, not yet a choice):**
  - `acl build` derives a synthetic ACL per document (version-hashed). The rules are in `config.toml [acl]`.
  - `user=` is optional on Retriever, AsyncRetriever, Pipeline.ask, the server's `Ask` and `/api/doc`. Unknown users are refused; forbidden documents return 404.
  - The BM25 side index `chunks-blocks-400-extras-meta-acl` carries `acl` and records its ACL version; a mismatch refuses search.
  - k-NN filters by permitted chunk ids on the unchanged vector index, because a 1.26 GB copy with `acl` does not fit on Docker's 16 GB disk. It selects the same chunks but costs about +83 ms per query, all of it from sending the id list.
  - ef_search is still 400 everywhere.
- **Trade-offs if chosen:**
  - A document whose sharing changes stays searchable by its old ACL until its chunks are updated.
  - Identity here is matched by name, a stand-in for SSO.
  - Any future cache must be keyed by the user's principals.
  - Permitted text still goes to Voyage and Anthropic.
- **Consequences:** with no user, retrieval is unchanged (282 of 282 identical rankings), so no evaluated number moves. If chosen with ef 1600, filtered queries need their own latency check on a host with the `acl` field on the vector index.
- **Interview questions:** `docs/permissions.md`, section 7.

- **Switched off for now (owner, 2026-12-26):** `enabled = false` under `[acl]` in `config.toml`. The code, the side index and the tests stay; the server and the CLI refuse a request that names a user until it is switched on.
- **Choice (owner, 2026-12-27):** B with E, as recommended, switched on: `enabled = true`. Filtered k-NN runs at `filtered_ef_search = 1600`; unfiltered queries keep 400, so no evaluated number moves.
- **Added in E48:** ef 1600 alone made narrow scopes worse. At 400 their graph walk returned fewer than 300 hits and OpenSearch fell back to exact search; at 1600 it returned 300 approximate ones (22 guests fell to 0.55-0.96 recall@300). So scopes under `exact_below = 20,000` permitted chunks are searched exactly, through the vector index's `knn.advanced.filtered_exact_search_threshold`, set by `acl index` and checked when the Retriever loads permissions. Result: recall@300 asker 0.864 → 0.972, colleague 0.837 → 0.948, guest 1.000; 0 leaks.
- **Scope:** both corpora (owner, 2026-12-27: "permissions full corpus par lagao"). The subset filters k-NN by an id list (E48). The full corpus has its own ACL (`acl-full.json`, 511,958 documents, 97,403 users, 50 groups), a BM25 side index, and an `acl` keyword on every chunk of the vector index, which was deleted and rebuilt in place because a copy did not fit on disk (owner's option A). The rebuilt index has 35 segments: forcemerge ran out of disk. E49: 0 leaks in 846 pairs and 390 attacks; filtered k-NN recall@300 0.989 / 0.978 / 0.999; filtered k-NN 330 ms at P50 and 3.4 s at P99, against 59 ms unfiltered. The app still serves the subset (`Retriever()` default).

## D34. Retrieval on the full corpus: query rewriting and rerank depth 300 (2026-12-27)
- **Question:** On all 512K documents, most lost gold documents never reach the reranker (E37: on dev, 63 of 454 are outside the fused top 300 and 28 sit in places 101-300). What should the served stack add, given that each fix costs latency?
- **Options** (dev, full corpus, 282 questions with gold documents; E38-E41):

| Option | Recall@10 | Facts in 5,000 | Correctness (plain answer) | Added latency | Rerank tokens per question |
| --- | ---: | ---: | ---: | --- | ---: |
| A. As before (E37) | 0.812 | 0.783 | 0.652 | – | 49.7K |
| B. Rerank the fused top 300 | 0.856 | 0.826 | not run | rerank P50 +0.2 s, P99 2.4 → 4.8 s | 148K |
| C. Rewriting + rerank top 300 | **0.877** | **0.852** | **0.716** | Haiku call P50 1.3 s, P99 3.0 s before the extra searches; rerank P99 3.2 s | 146K |
| D. Rewriting alone | 0.834 | 0.812 | not run | Haiku call | 49.1K |

- **Evidence:** C against A, paired: recall@10 +0.065 (+0.038 to +0.094), facts in 5,000 +0.068 (+0.043 to +0.095), correctness +0.064 (+0.018 to +0.110), semantic questions 0.413 → 0.627 correct. Giving the question half the RRF vote did not help (E40). Metadata headers in the answer blocks did not help either (E39) and are not part of this decision.
- **Choice:** C, chosen by the owner on the coding agent's recommendation. `[retrieval] rewrite = true`, `rerank_depth = 300` in `config.toml`.
- **Why:** the gain is largest where the full corpus hurts most, on reworded questions, and it reaches the answers.
- **How it works:** Claude Haiku 5.5 (effort low, structured outputs) writes two or three queries (`rewrite.py`). The question and each query go through BM25 and k-NN, top 300 each; plain RRF fuses every list; the reranker reads the fused top 300 against the original question. In the app, the question's own searches run while the rewrite call is in flight. If the rewrite fails, the question is searched alone and the error is kept.
- **Trade-offs accepted:**
  - Time to first token rises by about the rewrite call plus the extra searches and the larger rerank; not yet load tested. The E31-E32 latency numbers describe the stack before D34.
  - Three times the reranker input: about $3 per 1,000 questions after the free tokens, against $1, plus about $0.1 for Haiku.
  - Completeness questions (8-9 gold documents) lose a little: more candidates compete for ten places.
  - Fake-API load tests (`fakes.py`) leave the rewrite out, because there are no recorded rewrite times to replay.
- **Consequences:** a test run of the whole pipeline on the full corpus with this stack (E42), then README and RESUME on its numbers. A run with these settings writes to its own file (`-rewrite-rerank300`), so E37's runs stay.

## D35. HyDE for the k-NN half: not adopted (2026-12-27)
- **Question:** E43 left 13 single-document retrieval misses, mostly reworded semantic questions. Should k-NN search with a made-up answer passage (HyDE) instead of, or beside, the question, with BM25, the D34 rewrites and the reranker kept on the question (the owner's design)?
- **Evidence (E44, dev, 282 questions):** gold-document share in the fused top 300 is 0.935 for D34 and 0.938 for the best variants (+0.004, −0.001 to +0.012; 3 questions up, 1 down); the fused sets share 89-90% of their chunks. The passage's own k-NN list is weaker than the question's (gold share in the top 10: 0.518 against 0.592), better only on semantic questions. The HyDE call adds P50 2.6 s, against 1.3 s for the rewrite call.
- **Choice:** dropped, by the owner. Not reranked: the rule fixed before the run was to pay for a rerank only if a variant brought gold documents in. `hyde.py` and `full_retrieval_eval hyde` stay, to reproduce E44; the served stack never calls them.
- **Why:** on a corpus of one fictional company, a made-up passage carries generic names and numbers and lands among same-topic documents, the distractors that already cost the most (E43).
- **Learned on the way:** told only to "write a plausible detail", Haiku refused on 154 of 300 questions; saying that the passage is a search key nobody reads brought refusals to 0.
- **Consequences:** the next correctness lever is on the generation side (E43: 39 of 80 wrong answers had the answer in the context); the owner chose to test a larger answer model (E45).

## D36. Correctness on the full corpus: keep the cautious answer step, as a known limit (2026-12-27)
- **Question:** after D34, 39 of 80 wrong dev answers had the answer in the context (E43), mostly hedging or a same-topic document's answer. Is there a change worth adopting, or is this a limit?
- **Evidence (dev):**

| Tried | Correctness | Hidden evidence: wrong full answers | Cost |
| --- | --- | --- | --- |
| Plain prompt, Haiku (E41) | 0.716 | 40 / 51 (two runs) | $1.2 per 1,000 questions |
| HyDE for k-NN (E44, D35) | no gold documents gained, not run | – | +2.6 s call |
| Sonnet 5.6 answers (E45) | +0.018 (−0.014 to +0.050) | not run | 19x |
| Commit rule (E46) | +0.032 (+0.000 to +0.067) | 64 | same |

  On the subset's dev run with S2 (E28), S2 called only 2 of the 13 hedged wrong answers "sufficient"; it saw the same conflict ("candidates" 5, "versions" 5), so gating the commit rule on S2 would reach few of them.
- **Choice:** keep the served system (D34 retrieval, S2 with the candidates route, plain answers, quotes), by the owner. Correctness work on the full corpus stops here; the trade-off is written down in the README's Known limits.
- **Why:** the hedging that costs correctness is the behaviour that keeps answers partial when the evidence is missing. Every change tried moved along that trade-off; none moved it.
- **Judge checked (E47):** on 30 hedged dev answers the owner labelled, the judge fails 5 of 18 that the owner calls correct and passes 1 of 12 the owner calls wrong: somewhat strict, about +1 point of correctness by the owner's reading. Three of the commit rule's 16 gains (E46) were such false rejects, so its real gain is smaller still.
- **Consequences:** README Known limits; the test numbers stay those of E42.

## Open
- Filtered k-NN latency on the full corpus (E49): 330 ms at P50, 3.4 s at P99, cause not measured; the vector index has 35 segments, so `exact_below` applies per segment.

## Facts checked
- The paper's BM25 and vector baselines index title + content fields only, not metadata (`index_document_bm25.py`, `index_document_vectors.py`). Its shell agent searched the original JSON files, so it could see metadata.

## D37. What traces send to Langfuse: full text, user requests included (2026-12-27)

- **Context:** with only the question and answer (`content = "qa"`), Langfuse showed "undefined" input and output on most observations, and a wrong answer could not be debugged from its trace: the blocks, prompts and drafts were missing.
- **Options:** `none` (metadata only); `qa` (question, answer, rewrites); `all` without user requests (full text, but permissioned requests stay at `qa`); `all` everywhere.
- **Evidence:** a trace at `qa` showed 9 of 14 observations without input or output. A prompt holds the asker's permitted chunks, and Langfuse has no per-document access rules, so full text on a user request lets every project member read that user's chunks.
- **Choice (owner):** `all` everywhere: `content = "all"`, `all_with_user = true`. Every other step gets a metadata summary (counts, chunk ids, tokens).
- **Consequences:** traces carry about 20K tokens of text each (three 5,000-token prompts plus quote calls); units are counted per observation, so the free plan's 50k a month is unchanged. The corpus is synthetic (MIT), which is why this is acceptable here. For a real company: `qa` with `all_with_user = false`, or a self-hosted Langfuse with the corpus's access rules. Who asked is never sent.

## Minor
- `data/` is gitignored; profiling scripts live in `scripts/`.
- Four raw document ids are each shared by two different documents. We merge each pair, because `qst_0413` needs both tickets behind one id.
- The Phase 0 BM25 baseline uses OpenSearch with its standard analyzer, only because the paper did. This does not decide Gate D.
- `CLAUDE.md` stays out of the public repo.
- The web UI is a chat layout: a sidebar of past conversations kept in the browser's `localStorage` (40 at most), one turn per question, a stop button, and the source panel. Each question is still answered alone: follow-ups do not see earlier turns. `/api/examples` also returns each question's type, for the example cards.
- CI re-scores the dev run saved in `baselines/` and cannot search again, so after changing retrieval, search again and run `regression check RUN.jsonl`. It downloads only the questions file (409 KB, fixed revision and checksum).
- A parsed document is metadata plus blocks: one Slack message, email, call turn, comment or page section each. Only the fields the benchmark itself searches go into blocks; the rest is metadata.
- A document's location is the folder it is in, not the channel or space its record names, because comparing the two reveals documents misfiled on purpose (LEARNINGS 19).
- The original JSON files are read from the repo archive at commit `1c78f18` and kept as one parquet file instead of 511,962 small ones.
- Useful fields that a record does not count as searchable text (`action_items` in 6,156 of 10,173 calls, `commits` in 5,881 of 8,052 pull requests) are kept as `extra_blocks`. They stay out of search in Phase 1, so that its numbers compare with the baseline and the paper, and are measured on their own in Phase 2. Approved by the owner on 2026-12-20.
- Phase 3 answers read the best chunks up to 5,000 tokens (`context_tokens`), about 15 chunks. Free measurement on dev, final stack: answer words found 0.886 at 2,000, 0.914 at 5,000, 0.925 at 8,000, 0.933 at 12,000; gold documents shown 0.904, 0.934, 0.949, 0.956. Gains flatten after 5,000, and each 3,000 more tokens adds about $0.15 per 300 answers and about 0.5 s at P95. Answers at 2,000 and 8,000 are generated and cached but not judged. Chosen by the owner on 2026-12-24.
- Phase 4 app: FastAPI's own server-sent events (`fastapi.sse`, since 0.135) rather than WebSockets or `sse-starlette`, because answers flow one way; a page in plain HTML and JavaScript with no build step; locust for the load test. The pipeline was synchronous at first, with FastAPI running each stream in its thread pool; D31 made it async.
- The app runs S2 before the answer, where E30 answered first and checked afterwards; the context, prompts and settings are the same. Quote calls take at most 8 citations each, in parallel (E30's slow quote calls had 20 or more).
- The spend ledger keeps running totals and reads only lines added since its last read: a check scanned 40K lines in 42 ms, and a request makes five or six. The tokenizer that cuts the last chunk to the context budget is loaded once: it was loaded on every question, about 2 s.
