# Eval log

## Current best (dev split, full corpus)

| Stage | Config | Document recall@5 | Document recall@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| Retrieval | BM25 | 0.602 | 0.664 | 0.590 |

**Retrieval on the 50K subset** (dev, 282 questions with gold documents; easier than the full corpus)

| Config | Recall@10 | MRR | Answer words in 5,000 tokens |
| --- | ---: | ---: | ---: |
| BM25, `blocks-400` (E7) | 0.804 | 0.713 | 0.751 |
| BM25 + voyage-4-lite fused, `blocks-400` (E10) | 0.865 | 0.784 | 0.852 |
| Same, through OpenSearch HNSW fp16, ef_search 400 (E12) | 0.864 | 0.775 | 0.853 |
| Same + Voyage rerank-3-lite on the top 100 (E13) | 0.934 | 0.927 | 0.905 |
| Same on `blocks-400-extras`, metadata header in BM25 and the reranker (E15, D25) | 0.941 | 0.944 | 0.914 |

**Answers, dev** (E17, Phase 2 stack, 5,000-token context, prompt-only citations): correctness 0.810, completeness 0.761, faithfulness 0.910, citation precision 0.977, citation recall 0.812 (E5: 0.587, 0.564, 0.894, 0.981, 0.773).

**Test, 50K subset** (188 questions, run once at the end of Phase 2, E16): BM25 0.834 → fused 0.888 → final Phase 2 stack **0.955** recall@10, MRR 0.737 → 0.805 → **0.954**.

On the 188 test questions the last row (E15's stack) scores 0.955 recall@10 and MRR 0.954 (E16); the fused row scores 0.888 (BM25 0.834), E12.

**Answers, test** (E30, final pipeline: A+D quotes, S2 + candidates): correctness 0.815, faithfulness 0.869, citation precision 0.943 (strict, quotes), citation recall 0.751 (E6 baseline: 0.580, 0.889, 0.961, 0.776).

**Latency under load** (real APIs, laptop): E32, A3, 24 users, 2.56 questions/s, ttft P99 9.5 s, total P99 24.4 s. Our server alone, paid APIs faked: 16.3 questions/s at 160 users (E34).

**Answers** (dev split, 300 questions, judged by gpt-6-luna)

| Config | Correctness | Completeness | Faithfulness | Citation precision | Citation recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 top 5, whole documents, Claude Haiku 5.5 (E5) | 0.587 | 0.564 | 0.894 | 0.981 | 0.773 |

## Runs

### E1. BM25 reproduction (2026-12-18, `7424953`)

- **Config:** OpenSearch 3.10.1, standard analyzer, title + content, whole documents, default BM25, k=50, 511,958 documents.
- **Cost:** $0. **Latency:** P50 18 ms, P95 29 ms, P99 61 ms (300 dev queries, one at a time, local).
- **Takeaway:** Matches the paper. Reranking BM25's top 50 alone can reach at most 0.787, so the goal needs a second way of finding documents.

**Reproduction check.** The only use of test questions in this phase. No choice depended on it.

| Document recall@10, 470 labelled questions | Ours | Paper |
| --- | ---: | ---: |
| All | 68.4 (95% interval 64.6 to 72.4) | 68.4 |
| basic / semantic | 77.7 / 43.2 | 77.7 / 43.2 |
| intra-document / project | 90.0 / 65.5 | 90.0 / 65.5 |
| constrained / conflicting | 85.0 / 82.5 | 85.0 / 82.5 |
| completeness / miscellaneous | 46.5 / 90.0 | 46.5 / 90.0 |

**Dev split, recall by depth**

| Question type | n | @5 | @10 | @20 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All** | 282 | 0.602 | 0.664 (0.613 to 0.716) | 0.708 | 0.787 |
| basic | 105 | 0.705 | 0.743 | 0.762 | 0.819 |
| semantic | 75 | 0.373 | 0.427 | 0.480 | 0.600 |
| intra_document_reasoning | 24 | 0.875 | 0.917 | 0.917 | 1.000 |
| project_related | 24 | 0.428 | 0.645 | 0.769 | 0.889 |
| constrained | 18 | 0.806 | 0.861 | 0.917 | 0.972 |
| completeness | 12 | 0.299 | 0.365 | 0.431 | 0.478 |
| conflicting_info | 12 | 0.792 | 0.833 | 0.958 | 0.958 |
| miscellaneous | 12 | 0.750 | 0.833 | 0.833 | 0.917 |

**Failure examples (dev)**

- `qst_0178` (semantic): asks about "low bit math" and "the safest numeric mode"; the pull request says "precision annealing" and "kernel stability thresholds". Not in the top 50.
- `qst_0014` (basic): rollback approach of an air-gapped healthcare customer. The right call transcript is at rank 24. Three of the top five are CRM records of other healthcare customers.
- `qst_0303` (intra-document): who signs off the capacity intake rubric. Right document at rank 24.
- `qst_0410` (constrained): 502 errors with a large metadata header. The right Slack thread is at rank 40; its title is only the channel name, "support".
- `qst_0417` (conflicting): signing backup manifests. Both gold documents just miss, at ranks 12 and 13.

### E2. Judge against the owner's labels (2026-12-20, `8606a56`)

- **Config:** 30 dev answers (BM25 top 5, Claude Haiku 5.5), judged by three models at effort low, prompts version 1. Labels in `calibration/labels.md`, committed before any verdict was opened: 30 answers, 52 citations with a firm label, only one of them "not supported".
- **Cost:** $0.38 (terra) and $1.26 (gpt-5.4) by batch, $0.06 for luna. Luna's batch expired with 102 of 315 calls unfinished; those were made live.
- **Takeaway:** On correctness the three cannot be told apart, and none accepts an answer that the owner rejects. The citation labels cannot show whether a judge notices a wrong citation, because nearly all are right. E3 tests that.

| Judge | Correctness agreement (95% interval) | Kappa | False accepts / rejects | Citation agreement | Faithfulness: right on 26 clear disputes |
| --- | --- | ---: | --- | --- | ---: |
| gpt-6-luna | 27/30 (0.74 to 0.97) | 0.80 | 0 / 3 | 50/51 | 10 |
| gpt-6.1-terra | 26/30 (0.70 to 0.95) | 0.74 | 0 / 4 | 50/52 | 20 |
| gpt-5.4 | 28/30 (0.79 to 0.98) | 0.86 | 0 / 2 | 49/51 | 19 |

The last column covers the 46 of 267 sentences on which the judges disagree. Two blind Claude reviewers read the documents and called 26 of them clear. They are not human, share a model family with the answers, and did not see document titles.

**Disagreements with the owner**

- `qst_0441`: all three reject. The gold answer asks for internal notice 48 hours ahead, ours says T-24h.
- `qst_0239`: all three reject. Ours leaves out the SAML documentation and KMS notes.
- `qst_0364`: luna and terra reject, over conflicting event names.
- `qst_0133`: only terra rejects. "Must not drop by more than 3%" against "fails at 3% or more".
- `qst_0417` S6: luna calls "ASCII armored" missing, but the document says "GPG detached signatures (ASCII armored)".

### E3. Judge on planted citation errors (2026-12-20, `8606a56`)

- **Config:** `calibration/planted_citations.jsonl`: 46 citations with one planted error and 14 untouched ones, from dev answers outside the pilot and the labels. Errors written by a Claude subagent; two others checked all 69 drafts without knowing which were changed, and the 9 doubtful ones were dropped before any judge ran. Same citation prompt as E2.
- **Cost:** $0.73 live.
- **Takeaway:** With the current prompt luna cannot be trusted with citation precision. It usually sees the error and writes it in its reason, but then answers "partial", which the metric counts as good. That points to the prompt rather than the model.

| Judge | All errors caught (95% interval) | Number (13) | Name (12) | Condition (14) | Wrong document (7) | Right citations accepted (14) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | 29/46, 63% (49% to 75%) | 8 | 3 | 12 | 6 | 14 |
| gpt-6.1-terra | 41/46, 89% (77% to 95%) | 11 | 10 | 13 | 7 | 14 |
| gpt-5.4 | 44/46, 96% (85% to 99%) | 13 | 12 | 13 | 6 | 14 |

**Missed by luna**

- P12: "emits a `session_id` event". Its reason: "a `resume_token` event ..., not a `session_id` event". Verdict: partial.
- P02: "their procurement team is still reviewing". Its reason: "it says legal will review it". Verdict: partial.
- P18: "in two regions". Its reason: "on one region". Verdict: partial.
- P41: "Rafael added", but Jordan said it. Verdict: full, the only error luna did not mention.

**Considered:** counting "partial" as good only when the sentence's citations together support all of it. It would catch 45 of 46 here, but fail 11 of the 50 citations that the owner accepts.

### E4. Luna with a clearer citation prompt (2026-12-20, prompt `5abaddb`, test set `87c3f3c`)

- **Change:** the citation prompt now says that any different name, number, date or condition for the same thing is "contradicts", and that "partial" means the document is silent on the rest.
- **Config:** gpt-6-luna, effort low. The prompt was written after reading the misses in E3, so the first set no longer counts as a test. `calibration/planted_citations_2.jsonl` is new: 50 planted errors and 13 untouched citations from other questions, written by a Claude subagent that had not seen the prompt or E3. Two blind reviewers checked 70 drafts, and the 7 doubtful ones were dropped before luna ran. Luna ran on it once.
- **Pass rule, fixed beforehand:** at least 85% of the fresh errors caught, and at least 47 of the owner's 50 "supported" citations accepted.
- **Cost:** $0.06 live.
- **Takeaway:** Passed. The weakness was in our prompt, not in the model. The planted errors are Claude's idea of realistic errors, so the rate on real ones can differ.

| Check | Old prompt | New prompt |
| --- | ---: | ---: |
| First set, errors caught (used to write the prompt) | 29/46, 63% | 42/46, 91% |
| **Fresh set, errors caught** | not run | **47/50, 94% (84% to 98%)** |
| Fresh set, right citations accepted | not run | 13/13 |
| Owner's "supported" citations accepted | 50/50 | 49/50 |
| Owner's one "not supported" citation caught | no | yes |

Fresh set by kind: number 14/14, condition 14/14, name 10/12, wrong document 9/10.

**Missed**

- P48 (name): "autoscaler committed the snapshot", but the document says orchestrator. Verdict: full. Luna quotes "orchestrator" and still says that it matches.
- P01 (name): credits the tuning guidance to Aisha Rahman, who only asked about it. Verdict: partial.
- P44 (wrong document): the notes only mention random exemplar order. Verdict: partial.

**Not fixed:** luna's faithfulness verdicts, which are too strict (E2). That prompt was not changed.

### E5. Baseline answers: BM25 top 5 (2026-12-20, judged at `6cd3513`)

- **Config:** top 5 whole documents from BM25 on the full corpus, Claude Haiku 5.5 at effort low, prompt-only citations. Judge: gpt-6-luna with the E4 citation prompt. 300 dev questions, 0 failed calls after one retry.
- **Cost:** answers $0.52, judging $0.59 live. **Answer latency:** P50 3.4 s, P95 7.8 s.
- **Takeaway:** Search is the bottleneck, not the answering model. When BM25 finds every gold document the answer is right 97% of the time; when it finds none, 2%.

| Metric | Value | 95% interval |
| --- | ---: | --- |
| Correctness | 0.587 | 0.530 to 0.640 |
| Completeness | 0.564 | 0.511 to 0.611 |
| Completeness, counting only correct answers | 0.506 | 0.449 to 0.556 |
| Faithfulness | 0.894 | 0.875 to 0.911 |
| Citation precision | 0.981 | 0.972 to 0.988 |
| Citation recall | 0.773 | 0.749 to 0.796 |

Faithfulness reads low: luna is too strict there (E2). Citation precision counts a citation that supports part of its sentence.

**By what search found** (282 questions with gold documents)

| Gold documents in the top 5 | Questions | Correct | Completeness |
| --- | ---: | ---: | ---: |
| All | 154 | 150 (97%) | 0.866 |
| Some | 38 | 9 (24%) | 0.455 |
| None | 90 | 2 (2%) | 0.047 |

**By question type**

| Question type | n | Correctness | Completeness | Faithfulness | Citation precision | Citation recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 105 | 0.714 | 0.641 | 0.890 | 0.971 | 0.775 |
| completeness | 12 | 0.250 | 0.377 | 0.953 | 0.981 | 0.856 |
| conflicting_info | 12 | 0.750 | 0.779 | 0.818 | 0.981 | 0.698 |
| constrained | 18 | 0.667 | 0.788 | 0.912 | 0.994 | 0.773 |
| high_level | 6 | 0.500 | 0.361 | 0.917 | 1.000 | 0.829 |
| info_not_found | 12 | 1.000 | 1.000 | 0.941 | 1.000 | 0.867 |
| intra_document_reasoning | 24 | 0.875 | 0.786 | 0.889 | 0.987 | 0.847 |
| miscellaneous | 12 | 0.667 | 0.494 | 0.789 | 1.000 | 0.806 |
| project_related | 24 | 0.250 | 0.403 | 0.911 | 0.973 | 0.759 |
| semantic | 75 | 0.360 | 0.335 | 0.859 | 0.987 | 0.726 |

**Saying "I don't know":** all 12 unanswerable questions were handled correctly. 49 of 288 answerable ones were refused, but only one of those had every gold document in the context, so almost all are honest. The dangerous group is smaller: 17 wrong answers given without any warning, 16 of them after search had missed a gold document.

**Failure examples**

- `qst_0180` (semantic): asks for the mechanism that holds back a release until a replayed dry run passes. Gold: TrafficEscrow. We answered "traffic-lease", from a similar document. Cited, supported by its source, and wrong.
- `qst_0087` (basic): default forecast window. Gold: 5 minutes. We said 60 seconds, from another autoscaling ticket.
- `qst_0234` (semantic): rollout ramp. Gold: 10% to 100% in doublings, 24 hours each. We gave the ramp of another optimizer, with 10-minute steps.
- `qst_0176` (semantic): the right announcement was found, but two other blocks give other opening dates, so we refused to choose. Needs dates and recency (Phase 2).
- `qst_0225` (semantic): every owner and date is right, but we added that the source does not confirm the questionnaires are overdue. Judged incorrect, which is harsh.

**For Phase 3:** the 357 sentences that mention a "block" are judged faithful 78% of the time, the others 92%. Readers cannot see blocks, so the prompt should stop the model from talking about them.

### E6. Baseline on the test questions (2026-12-20, `4abb5a5`)

- **Config:** same as E5 on the 200 test questions. Phase-end run; no choice depends on it. Only totals were looked at, so no failure examples are listed here.
- **Cost:** answers $0.32, luna $0.43 live. GPT-5.4 (effort low) on correctness and completeness $1.74 by batch. **Answer latency:** P50 2.7 s, P95 7.0 s.
- **Takeaway:** Test agrees with dev within the error bars, so the dev numbers can be trusted so far.

| Metric, judged by gpt-6-luna | Dev | Test | 95% interval on test |
| --- | ---: | ---: | --- |
| Correctness | 0.587 | 0.580 | 0.510 to 0.650 |
| Completeness | 0.564 | 0.570 | 0.511 to 0.630 |
| Faithfulness | 0.894 | 0.889 | 0.863 to 0.913 |
| Citation precision | 0.981 | 0.961 | 0.946 to 0.977 |
| Citation recall | 0.773 | 0.776 | 0.745 to 0.808 |
| Document recall@5 | 0.602 | 0.634 | 0.571 to 0.695 |
| Document recall@10 | 0.664 | 0.714 | 0.653 to 0.772 |

By what search found (188 questions): all gold documents 101 of 108 correct (94%), some 5 of 24 (21%), none 1 of 56 (2%). All 8 unanswerable questions were handled correctly.

**Second judge.** GPT-5.4 and luna give the same correctness verdict on 191 of 200 answers (96%), and the same verdict on 846 of 904 answer facts (94%). Luna is slightly stricter on facts.

| Test questions | gpt-6-luna | gpt-5.4 | 95% interval, gpt-5.4 |
| --- | ---: | ---: | --- |
| Correctness | 0.580 | 0.575 | 0.510 to 0.645 |
| Completeness | 0.570 | 0.591 | 0.534 to 0.652 |

### E7. Chunking compared on the 50K subset (2026-12-21, `1b7a937`)

- **Config:** 50,000 documents, 282 dev questions. Seven chunkings, all with the title in front unless marked. Each searched three ways: BM25 (OpenSearch, standard analyzer), dense (BAAI/bge-small-en-v1.5, exact search, 512-token input), and both fused by reciprocal rank (k=60). A document ranks where its best chunk does. Run: `scripts/run_chunking_experiment.sh`.
- **Budget columns:** the model reads the best chunks (for `child-128`, their 400-token parents) until 5,000 tokens are used. "Facts" is the share of the gold answer's words found in that text, counting only text from gold documents and only words those documents contain. A free stand-in for a judge, not a judge.
- **Cost:** $0. About 3.5 hours of embedding on the laptop. **Search time** (P50): BM25 19 to 55 ms, exact dense 1 to 11 ms.
- **Takeaway:** `fixed-400`, `blocks-400` and `semantic-400` cannot be told apart (fused recall@10: fixed beat blocks on 18 questions, blocks beat fixed on 12). Titles matter, chunks of 128 or 200 tokens lose, and bge-small is far below BM25.

| Chunking | Chunks | BM25 recall@10 | Dense recall@10 | Fused recall@10 | Fused recall@50 | Fused facts in 5,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `whole` | 50,000 | 0.812 | 0.610 | 0.807 | 0.921 | 0.702 |
| `fixed-400` (60 overlap) | 201,799 | 0.801 | 0.658 | 0.811 | 0.910 | 0.770 |
| `blocks-400` | 207,927 | 0.804 | 0.645 | 0.788 | 0.908 | 0.759 |
| `semantic-400` | 262,394 | 0.805 | 0.614 | 0.790 | 0.907 | 0.763 |
| `blocks-200` | 434,177 | 0.790 | 0.637 | 0.775 | 0.890 | 0.742 |
| `child-128` (parents of 400) | 754,924 | 0.746 | 0.659 | 0.756 | 0.864 | 0.727 |
| `blocks-400`, no title | 207,927 | 0.797 | 0.615 | 0.769 | 0.886 | 0.715 |

Paired differences from `fixed-400`, fused, 95% intervals: `blocks-400` recall@10 -0.023 (-0.053 to +0.006), facts -0.011 (-0.036 to +0.012); `semantic-400` recall@10 -0.021 (-0.052 to +0.010), facts -0.007 (-0.034 to +0.017); `whole` facts -0.068 (-0.111 to -0.029); `child-128` recall@10 -0.055 (-0.094 to -0.017); no title, facts -0.056 (-0.090 to -0.027).

Fused recall@10 by type (fixed / blocks / semantic): semantic questions 0.587 / 0.493 / 0.547, completeness 0.382 / 0.437 / 0.403, conflicting 0.792 / 0.875 / 0.792; the other types within 0.04. These groups hold 12 to 75 questions, so the gaps are within noise.

**Failure examples** (`blocks-400`, fused):
- `qst_0043` (basic): p99 latency jump in us-west-2. The gold Slack thread, titled only "eng-runtime", is not in the top 300 chunks.
- `qst_0178` (semantic): "low bit math", "safest numeric mode"; the pull request says "precision annealing". Rank 123.
- `qst_0414` (conflicting): OOM or driver stalls in INC-9821. Gold documents at ranks 20 and 72.
- `qst_0437` (completeness): which team got the most postmortem action items. None of the nine postmortems is retrieved; a counting question is not answered by ranking.
- `qst_0362` (project): nine gold documents across Confluence, Jira and Slack; two in the top 10, the rest at ranks 27 to 154.

### E8. Whole documents with a model that reads them whole (2026-12-21, `1b7a937`)

- **Config:** 8,000 documents (all 445 dev gold documents plus others from the subset), 282 dev questions, dense only. Qwen/Qwen3-Embedding-0.6B reads up to 8,192 tokens, so nothing is cut off. Run: `scripts/check_long_context.py`. Scores are higher than in E7 because there is less to search; compare rows only with each other.
- **Cost:** $0, 98 minutes of embedding.
- **Takeaway:** Whole documents still lose to `blocks-400` when the model reads them whole, so `whole` losing in E7 is not only bge-small's 512-token limit. Qwen is far stronger than bge-small, which matters for Gate C.

| Model | Chunking | Recall@5 | Recall@10 | MRR | Facts in 5,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| bge-small (512 tokens) | `whole` | 0.654 | 0.702 | 0.634 | 0.664 |
| bge-small (512 tokens) | `blocks-400` | 0.688 | 0.734 | 0.667 | 0.702 |
| Qwen3 0.6B (8,192 tokens) | `whole` | 0.738 | 0.780 | 0.714 | 0.744 |
| Qwen3 0.6B (8,192 tokens) | `blocks-400` | 0.757 | 0.812 | 0.732 | 0.780 |

`whole` minus `blocks-400` with Qwen: recall@10 -0.032 (-0.064 to -0.000), facts in 5,000 -0.036 (-0.071 to -0.003).

### E9. Embedding models on the 8,000-document sample (2026-12-21, `7c629a4`)

- **Config:** the E8 sample (8,000 documents, 282 dev questions). Six models, each on `blocks-400` (D20) and `blocks-800`, exact search. Fused = with BM25 over the same sample chunks, reciprocal rank, k=60. Run: `python -m enterprise_qa.embed_eval run MODEL...` then `report`.
- **Cost:** OpenAI $0.39 (19.6M tokens). Voyage $0, within free tokens (20.6M tokens per model; a payment method was added because accounts without one are held to 10K tokens a minute). Local models: Qwen and harrier about 45 minutes per chunking each, bge-small a few minutes.
- **Takeaway:** voyage-4 leads alone (dense recall@10 +0.094 over harrier, +0.076 over OpenAI 3-small). With BM25 fused in, the gaps shrink to 3 points, and voyage-4-lite ties voyage-4. 800-token chunks help no model, so D20 stands.

| Model | Runs on | Dims | Dense recall@10 | Dense facts in 5,000 | Fused recall@10 | Fused facts in 5,000 | One query, P50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bge-small-en-v1.5 | laptop | 384 | 0.734 | 0.702 | 0.882 | 0.853 | 6 ms |
| Qwen3-Embedding-0.6B | laptop | 1024 | 0.812 | 0.780 | 0.916 | 0.881 | 23 ms |
| harrier-oss-v1-0.6b | laptop | 1024 | 0.829 | 0.800 | 0.920 | 0.882 | 22 ms |
| text-embedding-3-small | OpenAI | 1536 | 0.847 | 0.798 | 0.919 | 0.893 | 531 ms |
| voyage-4-lite | Voyage | 1024 | 0.904 | 0.882 | 0.952 | 0.913 | 353 ms |
| voyage-4 | Voyage | 1024 | 0.923 | 0.917 | 0.948 | 0.924 | 328 ms |

All rows `blocks-400`. API query times are from a laptop in India and include the network.

Paired differences, 95% intervals: voyage-4 minus voyage-4-lite, dense recall@10 +0.019 (+0.001 to +0.039), fused -0.004 (-0.016 to +0.008), fused facts +0.011 (+0.004 to +0.021). voyage-4 minus harrier, fused recall@10 +0.028 (+0.009 to +0.051). harrier minus Qwen, dense recall@10 +0.017 (-0.017 to +0.048). `blocks-800` minus `blocks-400`, dense recall@10, ranges from -0.019 to -0.002 across models, none above zero.

**Failure examples** (voyage-4, fused: 24 questions miss a gold document in the top 10; 9 completeness, 7 semantic, 6 project):
- `qst_0043` (basic): p99 jump in us-west-2. Still not found; the Slack thread's title is only "eng-runtime".
- `qst_0190` (semantic): "older route configuration payloads … rejected"; missed by every model.
- `qst_0242` (semantic): "a third party AI service into another company's cloud catalog", a roundabout way of saying a marketplace listing.
- `qst_0414` (conflicting): INC-9821, OOM or driver stalls. Neither gold document in the top 10.
- `qst_0437` (completeness): nine postmortems to count over; a ranking of 10 cannot hold them.

### E10. voyage-4-lite on the 50K subset (2026-12-21, `c398676`)

- **Config:** all 207,927 `blocks-400` chunks of the 50K subset embedded with voyage-4-lite (D21), exact search, 282 dev questions. Fused with E7's BM25 rankings, reciprocal rank, k=60. Compared with E7's bge-small on the same chunks and questions. Run: `python -m enterprise_qa.embed_eval subset voyage-4-lite`.
- **Cost:** $0, 64.3M tokens within the free tokens (84.9M of 200M now used for this model). 15 minutes to embed, about 71K tokens a second.
- **Latency:** exact search over 207,927 vectors of 1,024 numbers: P50 5 ms, P95 6 ms on the laptop, not counting the question's embedding (about 350 ms, E9).
- **Takeaway:** voyage-4-lite fused beats BM25 by 6.2 points of recall@10 (+0.027 to +0.098) and 10.1 points of answer words in 5,000 tokens (+0.069 to +0.133). With bge-small, fusing lowered recall; with voyage-4-lite it raises it (learning 26). Scores fall from the 8,000-document sample (0.952) to 0.865 here (learning 27).

| Search | Recall@5 | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.755 | 0.804 | 0.893 | 0.713 | 0.672 | 0.751 |
| bge-small dense | 0.595 | 0.645 | 0.740 | 0.552 | 0.543 | 0.610 |
| bge-small fused | 0.743 | 0.788 | 0.908 | 0.707 | 0.673 | 0.759 |
| voyage-4-lite dense | 0.716 | 0.790 | 0.908 | 0.694 | 0.681 | 0.773 |
| **voyage-4-lite fused** | **0.820** | **0.865** | **0.938** | **0.784** | **0.763** | **0.852** |

voyage-4-lite minus bge-small, 95% intervals: dense recall@10 +0.145 (+0.097 to +0.192), facts in 5,000 +0.163 (+0.121 to +0.205); fused recall@10 +0.077 (+0.041 to +0.115), facts +0.093 (+0.065 to +0.123).

Recall@10 by question type:

| Search | basic | completeness | conflicting | constrained | intra-document | misc | project | semantic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.876 | 0.489 | 0.917 | 0.972 | 1.000 | 0.917 | 0.885 | 0.587 |
| bge-small fused | 0.933 | 0.437 | 0.875 | 0.944 | 1.000 | 1.000 | 0.773 | 0.493 |
| voyage-4-lite dense | 0.905 | 0.445 | 0.792 | 0.889 | 0.833 | 1.000 | 0.745 | 0.627 |
| voyage-4-lite fused | 0.981 | 0.546 | 0.833 | 0.944 | 1.000 | 1.000 | 0.854 | 0.680 |

Fused trails BM25 alone on conflicting (-0.08) and project (-0.03) questions, a few questions each: a sign that equal weights are not best, for Gate E.

**Failure examples** (fused: 29 questions with no gold document in the top 10; 24 semantic, 2 basic, 2 completeness, 1 conflicting):
- `qst_0043` (basic): p99 jump in us-west-2. Missed by every configuration so far; the Slack thread's title is only "eng-runtime".
- `qst_0186` (semantic): "keeping long, stop-and-go chat sessions cheap without replaying the whole history", a paraphrase of session state caching with no shared keywords.
- `qst_0197` (semantic): the first 60-90 minutes of a major outage. Many runbooks and postmortems describe incident steps, so the gold one is outranked by look-alikes.
- `qst_0201` (semantic): Feb 14, 2026 APAC outage. Dates and region names are in the question, but the 50K subset holds many similar incident threads.
- `qst_0437` (completeness): nine postmortems to count over; a top 10 cannot hold them.

### E11. Vector stores: OpenSearch k-NN against pgvector, both HNSW (2026-12-21, `19f6b40`)

- **Config:** the 207,927 voyage-4-lite vectors of E10 (`blocks-400`, 50K subset), 282 dev questions, top 100 per question. Both stores: HNSW, M=16, ef_construction=128, inner product, in fp32 and fp16 (OpenSearch: faiss with `sq` 16 bits; pgvector: `halfvec` expression index). ef_search 100 / 200 / 400. Filtered runs keep only chunks from the source of the question's first gold document. Reference: exact search with numpy. OpenSearch 3.10.1 (2 GB heap) and Postgres 18.7 + pgvector 1.0.0 (shared_buffers 1.5 GB), both in Docker with 8 GB, timed from the client. Run: `python -m enterprise_qa.store_eval load opensearch|pgvector`, `search`, `report`.
- **Cost:** $0 (question vectors from Voyage's free tokens, about 10K tokens).
- **Takeaway:** in fp16 both stores give the same quality and speed: overlap@10 with exact 0.985-0.995, fused recall@10 within 0.012 of exact, P50 6-8 ms, P95 9-11 ms. fp16 loses nothing measurable against fp32 and halves the graph. Approximate search costs 1-4 points of dense recall@10 at ef 100-200, but fusion with BM25 hides most of it. pgvector loads 13x faster (binary COPY against JSON bulk) and builds faster, but has no BM25.

Building (sizes measured after the build finished):

| Store | Precision | Load s | Graph build s | Graph in memory | On disk |
| --- | --- | ---: | ---: | ---: | ---: |
| OpenSearch | fp32 | 235 | 126 (force-merge) | 842 MB | 1,661 MB |
| OpenSearch | fp16 | 258 | 224 (force-merge) | 436 MB | 1,255 MB |
| pgvector | fp32 | 19 | 114 | 1,624 MB index | 1,117 MB table + index |
| pgvector | fp16 | 19 | 35 | 541 MB index | 1,117 MB table + index |

OpenSearch's disk is about twice the raw vectors (850 MB in fp32), which fits it keeping a copy outside the faiss file; not checked in its docs. pgvector's table holds the fp32 vectors; the fp16 index holds its own copy.

No filter:

| Config | Overlap@10 | Overlap@100 | Dense recall@10 | Fused recall@10 | Fused facts in 5,000 | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exact (numpy, in process) | 1.000 | 1.000 | 0.790 | 0.859 | 0.848 | 5.4 | 6.5 | 8.2 |
| OpenSearch fp32 ef100 | 0.970 | 0.883 | 0.760 | 0.852 | 0.841 | 10.0 | 18.9 | 25.1 |
| OpenSearch fp32 ef200 | 0.989 | 0.951 | 0.769 | 0.847 | 0.844 | 7.2 | 12.7 | 16.7 |
| OpenSearch fp32 ef400 | 0.996 | 0.982 | 0.779 | 0.857 | 0.848 | 7.8 | 12.7 | 15.0 |
| OpenSearch fp16 ef100 | 0.962 | 0.882 | 0.749 | 0.853 | 0.841 | 5.5 | 8.0 | 10.4 |
| OpenSearch fp16 ef200 | 0.985 | 0.952 | 0.769 | 0.847 | 0.844 | 6.5 | 8.9 | 10.9 |
| **OpenSearch fp16 ef400** | 0.995 | 0.982 | 0.783 | 0.857 | 0.848 | 7.6 | 9.7 | 12.8 |
| pgvector fp32 ef100 † | 0.974 | 0.910 | 0.761 | 0.845 | 0.843 | 39.9 | 101.5 | 135.6 |
| pgvector fp32 ef200 ‡ | 1.000 | 1.000 | 0.790 | 0.859 | 0.848 | 323.5 | 392.8 | 503.2 |
| pgvector fp32 ef400 † | 0.995 | 0.987 | 0.779 | 0.858 | 0.848 | 31.4 | 123.8 | 187.5 |
| pgvector fp16 ef100 | 0.977 | 0.911 | 0.754 | 0.850 | 0.839 | 12.4 | 42.4 | 74.3 |
| pgvector fp16 ef200 | 0.987 | 0.963 | 0.769 | 0.851 | 0.846 | 6.3 | 9.0 | 10.9 |
| **pgvector fp16 ef400** | 0.995 | 0.988 | 0.779 | 0.858 | 0.848 | 7.6 | 10.9 | 12.0 |

† The 1.6 GB fp32 index does not fit in the 1.5 GB of shared_buffers, so pages come from the OS cache over Docker's file share: these times measure the cache, not HNSW.
‡ The planner chose a parallel sequential scan (exact search) instead of the index: perfect overlap, 324 ms.
Fused recall here (0.859 exact) is a little below E10 (0.865) because dense contributes its top 100 instead of 300.

Filtered to one source (a source holds from 1.5% of chunks, Jira and GitHub, to 39%, Slack):

| Config | Overlap@10 | Overlap@100 | Dense recall@10 | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact (numpy) | 1.000 | 1.000 | 0.841 | 1.5 | 15.4 | 34.4 |
| OpenSearch fp16 ef200 | 0.983 | 0.888 | 0.820 | 7.1 | 10.5 | 20.8 |
| OpenSearch fp16 ef400 | 0.988 | 0.900 | 0.834 | 7.7 | 10.2 | 12.1 |
| pgvector fp16 ef200 | 0.958 | 0.946 | 0.816 | 12.9 | 37.2 | 41.4 |
| pgvector fp16 ef400 | 0.998 | 0.996 | 0.837 | 50.3 | 102.7 | 111.6 |

OpenSearch at ef100 had P99 of 243-261 ms with a filter, from a few slow questions; the cause was not checked (its filtered search can switch to exact search). pgvector fp16 at ef 100-200 loses 4-6 points of overlap@10 with a filter; no list came back short, so its iterative scans filled the 100 rows. Why it lost overlap was not checked.

**Failure examples** (OpenSearch fp16 ef200, no filter): 6 questions have a gold document in exact search's top 10 but not in HNSW's. In 4 of them exact search ranked the gold chunk **first**, and HNSW's top 100 does not hold that chunk at all: the greedy walk never reached it (a local minimum or a poorly linked node), not a near-tie.
- `qst_0035` (basic): gold chunk rank 1 in exact (score 0.625, 11th 0.564); absent from HNSW's 100. Fusion still finds the document through BM25.
- `qst_0145` (basic): rank 1 in exact (0.654 against 0.512); absent from HNSW. The only one where the fused top 10 loses the gold document too.
- `qst_0456` (miscellaneous): rank 1 in exact (0.534 against 0.404); absent from HNSW, rescued by BM25.
- `qst_0117` (basic): rank 6, a near-tie (0.612 against 0.604); dropped just below the top 10.

### E12. The chosen stack on dev and test (2026-12-22, `07481d4` + `stack_eval.py`)

- **Config:** the Phase 1 stack end to end through OpenSearch: `blocks-400` with titles (D20), BM25 top 300 on `chunks-blocks-400`, voyage-4-lite (D21) k-NN top 300 on `vectors-blocks-400-fp16` (faiss HNSW, M=16, ef_construction=128, ef_search=400, D22), fused by reciprocal rank (k=60). 50K subset; 282 dev and 188 test questions with gold documents (all their gold documents are in the subset). Phase-end run; no choice depends on it. Run: `python -m enterprise_qa.stack_eval run --split dev|test`, `report`.
- **Cost:** $0 (188 test questions embedded within Voyage's free tokens).
- **Latency:** server round trips timed from the client on the laptop, after 20 untimed warm-up queries. Fused adds the two searches as if run one after the other. The question's Voyage call (about 350 ms P50, E9) is not included.
- **Takeaway:** test agrees with dev. Fusion adds 5-6 points of recall@10 over BM25 on both splits, with intervals clear of zero, and most of it comes from "semantic" questions (test 0.540 to 0.740). HNSW in the server loses nothing against E10's exact search on dev (fused recall@10 0.864 against 0.865).

| Search | Split | Recall@5 | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 | P50 ms | P95 ms | P99 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | dev | 0.755 | 0.804 | 0.893 | 0.713 | 0.672 | 0.751 | 37.0 | 60.4 | 72.3 |
| dense | dev | 0.712 | 0.783 | 0.899 | 0.690 | 0.677 | 0.765 | 14.7 | 25.4 | 53.4 |
| **fused** | dev | 0.811 | 0.864 | 0.937 | 0.775 | 0.752 | 0.853 | 52.0 | 82.8 | 109.9 |
| BM25 | test | 0.766 | 0.834 | 0.926 | 0.737 | 0.690 | 0.772 | 29.1 | 36.1 | 38.3 |
| dense | test | 0.732 | 0.802 | 0.905 | 0.710 | 0.693 | 0.762 | 14.6 | 17.5 | 19.1 |
| **fused** | test | 0.838 | 0.888 | 0.955 | 0.805 | 0.783 | 0.846 | 43.8 | 51.1 | 55.1 |

Fused minus BM25, 95% interval of the paired difference:

| Metric | Dev | Test |
| --- | --- | --- |
| Recall@10 | +0.060 (+0.024 to +0.096) | +0.054 (+0.016 to +0.096) |
| MRR | +0.062 (+0.023 to +0.101) | +0.068 (+0.024 to +0.113) |
| Facts in 5,000 | +0.101 (+0.068 to +0.134) | +0.074 (+0.037 to +0.113) |

Recall@10 by question type (BM25 / dense / fused):

| Type | Dev n | Dev | Test n | Test |
| --- | ---: | --- | ---: | --- |
| basic | 105 | 0.876 / 0.895 / 0.981 | 70 | 0.943 / 0.829 / 0.929 |
| semantic | 75 | 0.587 / 0.627 / 0.680 | 50 | 0.540 / 0.660 / 0.740 |
| project_related | 24 | 0.885 / 0.745 / 0.854 | 16 | 0.838 / 0.850 / 0.902 |
| intra_document_reasoning | 24 | 1.000 / 0.833 / 1.000 | 16 | 1.000 / 0.812 / 1.000 |
| constrained | 18 | 0.972 / 0.889 / 0.944 | 12 | 0.958 / 1.000 / 1.000 |
| completeness | 12 | 0.489 / 0.445 / 0.546 | 8 | 0.861 / 0.699 / 0.814 |
| conflicting_info | 12 | 0.917 / 0.792 / 0.792 | 8 | 1.000 / 0.938 / 1.000 |
| miscellaneous | 12 | 0.917 / 0.917 / 1.000 | 8 | 1.000 / 1.000 / 1.000 |

Types with 8-18 questions move by one question at a time, so their differences are noise. As in E6, only totals and types were looked at on test, so no test failures are listed. Dev failures are in E10 and E11.

### E13. Gate E: fusion weights and rerankers on the fused list (2026-12-22, `1f8136a`)

- **Config:** dev only, 282 questions, starting from E12's cached BM25 and HNSW rankings (top 300 each). Fusion: weighted RRF, score = w / (k + BM25 rank) + (1 − w) / (k + dense rank), k in {10, 30, 60, 100}, w in {0.2 … 0.8}; 5-fold cross-validation picks a config on four folds, chosen by recall@10, and scores the fifth. Rerankers: the fused top 50 (or 100) chunks, title in front, scored against the question; the rest stay below in fused order. Voyage `rerank-3-lite` and `rerank-3` (API, truncation on); `Qwen/Qwen3-Reranker-0.6B` and `BAAI/bge-reranker-v2-m3` via sentence-transformers 6.3 `CrossEncoder` on the laptop's GPU (MPS), max 1,024 tokens per pair, default prompts. Rerank latency is one call per question timed from the client, after one untimed warm-up. Run: `python -m enterprise_qa.rerank_eval fusion`, `rerank MODEL --depth N`, `report`.
- **Cost:** $0. Voyage free tokens: rerank-3-lite 15.6M, rerank-3 5.2M (of 200M each). Local runs: Qwen about 31 minutes, bge about 20 minutes.
- **Takeaway:** a reranker is the biggest gain since fusion. rerank-3-lite on the top 100 adds 7.0 points of recall@10 and 15 points of MRR over fused search, for about 630 ms per question. rerank-3 is no better than lite and slower. Tuning the fusion weights loses on held-out folds, so plain RRF stays.

Fusion weights, recall@10 (rows k, columns BM25 weight w):

| k | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.805 | 0.830 | 0.849 | 0.864 | 0.861 | 0.843 | 0.822 |
| 30 | 0.814 | 0.834 | 0.839 | 0.861 | 0.864 | 0.845 | 0.832 |
| 60 | 0.822 | 0.842 | 0.849 | **0.864** | 0.862 | 0.853 | 0.838 |
| 100 | 0.837 | 0.850 | 0.857 | 0.863 | 0.864 | 0.851 | 0.844 |

The folds chose four different configs (k=100 w=0.6, k=60 w=0.5, k=10 w=0.5 twice, k=30 w=0.6). Cross-validated minus plain RRF: recall@10 −0.020 (−0.044 to +0.005), MRR −0.003, facts in 5,000 −0.029 (−0.051 to −0.009). The grid is flat near w=0.5, and picking its peak only fits noise.

Rerankers:

| Run | Recall@5 | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 | Rerank P50 ms | P95 | P99 | $ per 1,000 questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fused (E12) | 0.811 | 0.864 | 0.937 | 0.775 | 0.752 | 0.853 | - | - | - | 0 |
| **rerank-3-lite, top 100** | **0.904** | **0.934** | **0.961** | **0.927** | **0.874** | **0.905** | 632 | 1,380 | 2,071 | 0.73 |
| rerank-3-lite, top 50 | 0.890 | 0.915 | 0.937 | 0.918 | 0.865 | 0.891 | 601 | 917 | 1,746 | 0.37 |
| rerank-3, top 50 | 0.888 | 0.909 | 0.937 | 0.919 | 0.860 | 0.889 | 814 | 2,066 | 3,461 | 0.92 |
| Qwen3-Reranker-0.6B, top 50 | 0.860 | 0.901 | 0.937 | 0.792 | 0.803 | 0.875 | 5,494 | 6,131 | 7,120 | 0 (laptop) |
| bge-reranker-v2-m3, top 50 | 0.856 | 0.895 | 0.937 | 0.830 | 0.807 | 0.862 | 3,525 | 4,092 | 4,761 | 0 (laptop) |

Minus fused, 95% interval of the paired difference:

| Run | Recall@10 | MRR | Facts in 5,000 |
| --- | --- | --- | --- |
| rerank-3-lite, top 100 | +0.070 (+0.040 to +0.104) | +0.151 (+0.116 to +0.189) | +0.052 (+0.031 to +0.074) |
| rerank-3-lite, top 50 | +0.051 (+0.023 to +0.080) | +0.143 (+0.109 to +0.179) | +0.039 (+0.023 to +0.056) |
| rerank-3, top 50 | +0.046 (+0.017 to +0.075) | +0.143 (+0.110 to +0.180) | +0.036 (+0.019 to +0.054) |
| Qwen3-Reranker-0.6B, top 50 | +0.037 (+0.013 to +0.063) | +0.016 (−0.019 to +0.054) | +0.022 (+0.005 to +0.041) |
| bge-reranker-v2-m3, top 50 | +0.032 (+0.003 to +0.061) | +0.055 (+0.021 to +0.090) | +0.009 (−0.008 to +0.028) |

Recall@10 by question type (fused → rerank-3-lite top 100): semantic 0.680 → 0.893 (75), conflicting_info 0.792 → 0.958 (12), constrained 0.944 → 1.000 (18), basic 0.981 → 0.990 (105), project_related 0.854 → 0.857 (24), completeness 0.546 → 0.528 (12); intra_document_reasoning and miscellaneous stay at 1.000.

Notes:
- Qwen3's MRR gain (+0.016) is far below what its model card suggests against bge. The setup (sentence-transformers' default prompt, 1,024-token cap) was not checked against the card's own transformers code, so this may understate it.
- Local times are on a laptop GPU with batches of 10; a server GPU would be much faster. On a CPU-only host they would be slower.
- Voyage times include the network round trip from the laptop.

**Failure examples** (rerank-3-lite top 100 pushed a gold document out of the fused top 10 in 14 questions; four of the five shown are project_related, multi-part questions):
- `qst_0356` (project_related, 4 gold documents): asks for an incident's type, owner and fix targets. The incident ticket and the SLA matrix rank 1 and 2 and the taxonomy page 10, but the email thread on the owner-mapping dispute falls from fused rank 5 to 13: each chunk is scored against the whole question, so documents that answer one part score below near-duplicates of the main incident.
- `qst_0341` (project_related): the 429 ticket stays first, but the SLO policy page, which answers only the "verify SLOs" part, falls from 8 to 18 behind Slack threads about the same incident.
- `qst_0256` (semantic): the gold ticket falls from 4 to 37. The three tickets ranked above it describe the same symptom (pinned sessions falling back to a cheaper build during a canary) with different causes; the dataset plants such near-duplicates, and the reranker preferred their wording.
- `qst_0357`, `qst_0365` (project_related): gold documents drop just out of the top 10 (8 → 14, 7 → 15).

Splitting multi-part questions into sub-questions (option D, query rewriting) is the obvious next experiment for these.

### E14. `extra_blocks` in searchable text (2026-12-22, `48a42e1` + chunk-set options)

- **Config:** `blocks-400-extras`: `blocks-400` plus each document's `extra_blocks` (fields the benchmark does not search, such as call action items and pull request commits; D19 Minor), appended after the normal blocks so earlier chunks keep their ids and text. In the 50K subset 2,967 documents gain text: 2,338 chunks change and 1,228 are new (209,155 against 207,927). Only those 3,566 were embedded; the rest reuse E10's vectors. Same stack as E12 + E13: BM25 and HNSW fp16 top 300 in OpenSearch, plain RRF, rerank-3-lite on the top 100. Dev only. "Facts" are counted against whole documents *with* their extra text (`whole-extras`) for both rows, so words found only in the extra text can count; this moves the chosen rows by at most 0.001 from E13. 64 dev questions have a gold document that gained text. Run: `chunking build blocks-400-extras whole-extras`, `stack_eval build --chunks blocks-400-extras`, `stack_eval run --split dev --chunks …`, `rerank_eval rerank rerank-3-lite --depth 100 --chunks …`, `rerank_eval compare --chunks blocks-400-extras`.
- **Cost:** $0 (about 1M voyage-4-lite tokens and 10M rerank-3-lite tokens, both free).
- **Takeaway:** no change in finding documents (recall@10 identical after reranking), and a small gain in answer words for the questions it touches: +1.1 points of facts in 5,000 after reranking (+0.1 to +2.5). The gold documents were already found through their main text; the extra fields add some of the answer's words to what the model reads.

| Run | Questions | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chosen, reranked | all 282 | 0.934 | 0.961 | 0.927 | 0.873 | 0.904 |
| with extras, reranked | all 282 | 0.934 | 0.962 | 0.927 | 0.875 | 0.906 |
| chosen, reranked | 64 touched | 0.903 | 0.941 | 0.916 | 0.860 | 0.901 |
| with extras, reranked | 64 touched | 0.903 | 0.943 | 0.918 | 0.872 | 0.912 |

With extras minus chosen (95% interval of the paired difference):

| Stage | Questions | Recall@10 | MRR | Facts in 5,000 |
| --- | --- | --- | --- | --- |
| fused | all | +0.002 (−0.004 to +0.011) | −0.001 (−0.011 to +0.007) | −0.001 (−0.006 to +0.002) |
| reranked | all | +0.000 | +0.001 (+0.000 to +0.002) | +0.002 (−0.000 to +0.006) |
| fused | touched | +0.000 | +0.000 | +0.005 (+0.001 to +0.011) |
| reranked | touched | +0.000 | +0.003 (+0.000 to +0.008) | +0.011 (+0.001 to +0.025) |

**Examples** (rank of a gold document that gained text, after reranking, chosen → with extras):
- `qst_0450` (completeness, 13 gold documents): one rises from 103 to 14 and another enters the top 300 at 106; four others drop by one place each as it moves past them. The only question where ranks move by more than 4.
- `qst_0362` (project_related): 36 → 32. `qst_0247` (semantic): 3 → 2.
- `qst_0366` (project_related): 17 → 18, the largest drop outside `qst_0450`.
Almost every other touched gold document keeps its rank.

### E15. Metadata in searchable text (2026-12-22, `3292ece` + `meta_eval.py`)

- **Config:** base is the chosen stack on `blocks-400-extras` (D24), dev only. Each document gets a one-line header from its parsed metadata: source, author, created date, updated date (if different), status, labels, then the source's own fields (a Jira key, priority and components; a call's customer and call type; a deal id), each value cut to 80 characters. Example: `Source: Jira | Author: Owen Phillips | Date: 2026-01-20 | Updated: 2026-01-23 | Status: Resolved | Labels: 429, priority-routing, … | key: SUP-18421 | …`. Headers have a median of 102 characters and a maximum of 1,323 (about 300 tokens), in front of chunks of at most 400 tokens. Every chunk of a document gets the same header. Three rows: header in the BM25 index only; then reranked with plain chunks; then the reranker also reads the header. The vectors are unchanged (adding the header there means embedding every chunk again). Facts against `whole-extras`. Run: `python -m enterprise_qa.meta_eval run`, `report`.
- **Cost:** $0 (about 24M rerank-3-lite free tokens). The header raises reranker input from about 36.7K to 49.2K tokens per question (+34%), so about $0.98 instead of $0.73 per 1,000 questions after the free tokens. Latency was not timed in this run.
- **Takeaway:** a small, consistent gain, mostly in ordering: with the header in BM25 and the reranker, MRR +0.017 (+0.005 to +0.031), facts in 5,000 +0.008 (+0.002 to +0.016), recall@10 +0.007 (−0.001 to +0.017). It helps where a question names a time or a source ("February 2026", "Fireflies sales calls") and hurts some broad counting questions.

| Run | Recall@5 | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base, fused | 0.809 | 0.866 | 0.941 | 0.774 | 0.753 | 0.851 |
| header in BM25, fused | 0.815 | 0.865 | 0.952 | 0.775 | 0.762 | 0.857 |
| base, reranked | 0.904 | 0.934 | 0.962 | 0.927 | 0.875 | 0.906 |
| header in BM25, reranked | 0.908 | 0.939 | 0.966 | 0.932 | 0.880 | 0.912 |
| **header in BM25 and reranker, reranked** | **0.916** | **0.941** | **0.966** | **0.944** | **0.886** | **0.914** |

Minus base, 95% interval of the paired difference:

| Run | Recall@10 | MRR | Facts in 5,000 |
| --- | --- | --- | --- |
| header in BM25, fused | −0.001 (−0.023 to +0.022) | +0.001 (−0.015 to +0.016) | +0.005 (−0.013 to +0.023) |
| header in BM25, reranked | +0.005 (−0.001 to +0.014) | +0.004 (+0.000 to +0.012) | +0.006 (+0.001 to +0.013) |
| header in BM25 and reranker, reranked | +0.007 (−0.001 to +0.017) | +0.017 (+0.005 to +0.031) | +0.008 (+0.002 to +0.016) |

Recall@10 by question type (base reranked → header in BM25 and reranker): completeness 0.528 → 0.573 (12), conflicting_info 0.958 → 1.000 (12), semantic 0.893 → 0.907 (75), project_related 0.857 → 0.855 (24); basic, constrained, intra_document_reasoning and miscellaneous unchanged. In fused search alone, the header raises recall@50 (0.941 → 0.952) but not recall@10; the reranker is what turns the deeper hits into top ranks.

**Examples** (gold document rank, base reranked → header in BM25 and reranker):
- `qst_0190` (semantic, "In the February 2026 update to our inference tuning product…"): the Confluence page dated 2026-02-18 goes from outside the top 300 to rank 1. With the header, BM25 ranks it 41 and fusion 73, so it reaches the reranked top 100; the reranker then ranks it first with or without the header in its input. The month does not match in BM25, because the analyzer splits the date into "2026", "02" and "18"; the match comes from "2026" and the header's other words. (Corrected 2026-12-23: the first version said the date matched.)
- `qst_0450` (completeness, "How many Fireflies sales-call transcripts mention … data residency?"): two Fireflies calls move from 173 to 1 and from 106 to 8. "Source: Fireflies" and the call type match the question.
- `qst_0438` (completeness): two Jira tickets rise from outside the top 300 to 4 and from 22 to 6, but a Confluence page falls from 7 to 89.
- `qst_0439` (completeness, "How many internal incident writeups … describe activating automatic fallback?"): a Confluence page falls from 6 to outside the top 300. Long headers of other incident documents match "incident" better.
- `qst_0379` (project_related): three gold documents each drop three places (9 → 12, 4 → 7, 7 → 10).

### E16. The final Phase 2 stack on the test split (2026-12-23, `2d79b45` + `meta_eval final`)

- **Config:** `blocks-400-extras` (D24); BM25 top 300 over metadata header + title + text (D25) and voyage-4-lite k-NN top 300 (OpenSearch HNSW fp16, ef_search 400, D22); plain RRF; Voyage rerank-3-lite on the fused top 100, reading header + title + text (D23, D25). 188 test questions with gold documents, 50K subset. Facts against `whole-extras`. Run once, totals only; no failure examples are read on test. Run: `python -m enterprise_qa.stack_eval run --split test --chunks blocks-400-extras`, `python -m enterprise_qa.meta_eval run --split test`, `final`.
- **Cost:** $0 (about 9.4M rerank-3-lite free tokens, 50.0K per question; question vectors were cached from E12).
- **Latency** (laptop to local OpenSearch and to Voyage; question embedding, about 350 ms, not included): BM25 + k-NN in sequence P50 31 ms, P95 44 ms, P99 54 ms; rerank P50 653 ms, P95 1,188 ms, P99 2,210 ms; together P50 689 ms, P95 1,223 ms, P99 2,241 ms. The reranker is 95% of retrieval time.
- **Takeaway:** test agrees with dev and is slightly higher. Against Phase 1's BM25 on the same questions, recall@10 +0.121 (+0.075 to +0.170) and MRR +0.218 (+0.169 to +0.269); against Phase 1's fused search, recall@10 +0.067 (+0.032 to +0.107) and MRR +0.149 (+0.107 to +0.193). These are 50K-subset numbers; the full corpus is run before deployment (D26).

| Run (test) | Recall@5 | Recall@10 | Recall@50 | MRR | Facts in 2,000 | Facts in 5,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25, `blocks-400` (E12) | – | 0.834 | – | 0.737 | – | 0.772 |
| Fused, `blocks-400` (E12) | – | 0.888 | – | 0.805 | – | 0.846 |
| Fused, header in BM25, `blocks-400-extras` | 0.831 | 0.881 | 0.959 | 0.812 | 0.777 | 0.842 |
| **Reranked, header in BM25 and reranker** | **0.945** | **0.955** | **0.979** | **0.954** | **0.883** | **0.917** |

E12's facts are against `whole`, E16's against `whole-extras`, so the facts columns are not strictly comparable across them; recall and MRR count documents and are.

Reranked minus fused, same chunk set: recall@10 +0.074 (+0.038 to +0.115), MRR +0.142 (+0.099 to +0.186), facts in 5,000 +0.075 (+0.045 to +0.109).

Recall@10 by question type (fused → reranked): basic 0.943 → 0.986 (70), semantic 0.700 → 0.920 (50), completeness 0.814 → 0.902 (8), constrained 1.000 → 0.958 (12), project_related 0.881 → 0.865 (16); conflicting_info, intra_document_reasoning and miscellaneous 1.000 in both (8, 16, 8). As on dev, the reranker's gain is in reworded (semantic) questions, and it costs a little on multi-document project and constrained questions (learning 33).

### E17. Phase 3 baseline: the Phase 2 stack feeds the Phase 0 prompt (2026-12-24, `a4953ee`)

- **Config:** all 300 dev questions retrieved by `retrieve.py` (the D20-D25 stack, one question at a time). The best reranked chunks up to 5,000 tokens (about 15) go to Claude Haiku 5.5 at effort low with the unchanged Phase 0 prompt: numbered blocks, a citation per sentence, `ANSWER_NOT_IN_CONTEXT` when the blocks lack the answer. Only the context changed from E5. Judge: gpt-6-luna, live (a batch sat at 0 of 2,668 calls for 12 hours and was cancelled at no cost). Run: `python -m enterprise_qa.retrieve run --split dev`; `python -m enterprise_qa.answering data/cache/retrieve/dev.jsonl --chunks blocks-400-extras`; `python -m enterprise_qa.judge run ANSWERS --model gpt-6-luna`.
- **Cost:** answers $0.35 (Anthropic); judging $0.60 live (OpenAI); retrieval within Voyage's free tokens. Answers at 2,000 and 8,000 tokens were generated too ($0.20 and $0.50) and not judged (DECISIONS Minor).
- **Latency:** retrieval P50 1,123 ms, P95 2,088 ms, P99 2,759 ms (embed 390, BM25 37, k-NN 12, rerank 669 at P50); answer P50 2,724 ms, P95 7,169 ms.
- **Takeaway:** better search alone lifted correctness from 0.587 to 0.810 (+0.223, +0.167 to +0.283, paired) and completeness from 0.564 to 0.761. Citation precision is already 0.977, above the 90% goal, with prompt-only citations. What is left for Gate F is faithfulness (0.910: about 1 claim in 11 is not supported by the context) and citation recall (0.812: about 1 claim in 5 is not fully covered by its citations).

| Metric | E5 (BM25, whole documents) | E17 | 95% interval, E17 |
| --- | ---: | ---: | --- |
| Correctness | 0.587 | **0.810** | 0.767 to 0.853 |
| Completeness | 0.564 | **0.761** | 0.723 to 0.799 |
| Combined | 0.506 | 0.699 | 0.652 to 0.743 |
| Faithfulness | 0.894 | 0.910 | 0.893 to 0.924 |
| Citation precision | 0.981 | 0.977 | 0.968 to 0.984 |
| Citation recall | 0.773 | 0.812 | 0.790 to 0.832 |

By question type (correctness / completeness / faithfulness / citation recall): basic 0.933 / 0.871 / 0.944 / 0.806 (105); semantic 0.733 / 0.626 / 0.841 / 0.774 (75); intra_document_reasoning 0.875 / 0.871 / 0.849 / 0.833 (24); project_related 0.417 / 0.468 / 0.923 / 0.833 (24); constrained 0.944 / 0.867 / 0.955 / 0.811 (18); completeness 0.333 / 0.497 / 0.921 / 0.821 (12); conflicting_info 0.750 / 0.842 / 0.948 / 0.810 (12); info_not_found 1.000 / 1.000 (12); miscellaneous 1.000 / 0.835 (12); high_level 0.833 / 0.689 (6). Multi-document questions (project_related, completeness) are now the weak spot, as in retrieval (learning 33).

Refusals: of 288 answerable questions, 224 full answers, 55 partial, 4 declined in prose and 5 with the marker; 9 false refusals, 6 of them with every gold document in the context. Of the 12 unanswerable questions, 5 used the marker, 6 declined in prose, 1 answered partly, and none was answered wrongly. (The 300 dev questions include 18 without gold documents: these 12 unanswerable ones and 6 high_level ones. An earlier count of marker use on "18 no-answer questions" mixed the two groups.)

Where the gold evidence was: all of it in the context for 251 questions (219 correct), not all of it for 31 (7 correct), none listed for 18 (17 correct).

**Failure examples:**
- `qst_0014` (basic, unsupported claim): "Priya Raman said they … roll back manually." In the call, Jake, not Priya, said rollback was manual. Attribution across speakers in a transcript.
- `qst_0003` (basic, unsupported claim): the answer says the acceptance criteria are "in the first block"; they are in block 9. The model describes the context instead of answering from it.
- `qst_0053` (basic, bad citation): a cited chunk contradicts the sentence: it says `route_id` may be dropped entirely over the cap, while the sentence says the remainder goes to `__other__`.
- `qst_0143` (basic, false refusal): the marker, although every gold document was in the context.
- `qst_0043` (basic, incorrect): a different cause and mitigation from the gold answer; the tenant-32 burst and KV-cache churn are missing.

### E18. Gate F: quoted citations (B) and an LLM verifier (C) (2026-12-24, `8c632ab`)

- **Config:** same retrieval and 5,000-token context as E17, dev, judged by gpt-6-luna live.
  - **B, quotes:** `answering --style quotes`. Structured outputs (JSON schema) ask for each sentence with its blocks and a word-for-word quote per block; otherwise the E17 rules. `max_tokens` 4,000.
  - **B-drop:** `citing quotes` removes citations whose quote is not word for word in the chunk (the judge's own rule) and sentences left without any.
  - **C-drop:** `citing verify` runs Claude Haiku 5.5 (effort low) over each E17 answer, showing only the cited blocks; sentences it calls unsupported, including any without a citation, are removed.
- **Cost:** answers B $0.41, verifier $0.12 (Anthropic); judging $0.74 for the three (OpenAI).
- **Latency:** B answers P50 3,547 ms, P95 10,111 ms (E17: 2,724 and 7,169). The verifier adds one call per answer (not timed here).
- **Takeaway:** neither enforcement beat the plain prompt on the answers themselves.
  - Quotes raised citation recall from 0.812 to 0.926 and faithfulness slightly (0.910 to 0.922). But answers became 42% shorter (77 words against 132), and correctness fell 5 points and completeness 8.
  - The verifier removed 154 sentences, most of them true: correctness fell 5 points.
  - Citation precision is 0.98-0.99 in every row, so the 90% goal does not separate the options.

| Run | Correctness | Completeness | Faithfulness | Citation precision | Citation recall | Words per answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E17, prompt only | **0.810** | **0.761** | 0.910 | 0.977 | 0.812 | 132 |
| B, quotes | 0.759 | 0.683 | **0.922** | 0.984 | 0.926 | 77 |
| B-drop | 0.759 | 0.679 | 0.920 | **0.993** | **0.933** | 77 |
| C-drop, verifier | 0.763 | 0.730 | 0.913 | 0.978 | 0.860 | 125 |

Minus E17, paired 95% intervals:

| Run | Correctness | Completeness |
| --- | --- | --- |
| B | −0.050 (−0.084 to −0.020) | −0.079 (−0.105 to −0.055) |
| B-drop | −0.050 (−0.084 to −0.020) | −0.083 (−0.109 to −0.059) |
| C-drop | −0.047 (−0.077 to −0.020) | −0.031 (−0.049 to −0.013) |

**Notes:**
- **B, failures:** 1 of 300 answers ran out of output tokens, because the JSON with quotes is long.
- **B, the quote check:** quotes were almost always exact; the check changed 11 answers and removed 7 sentences.
- **B, by question type:** correctness fell most on constrained (0.944 to 0.722) and project_related (0.417 to 0.292) questions. 20 answers went from correct to incorrect, and 5 the other way.
- **B, refusals:** 10 of 12 unanswerable questions used the marker (E17: 5). 11 false refusals (E17: 9).
- **C, the verifier as a detector,** against the judge's verdicts on E17 claims:
  - It called 150 sentences unsupported. The judge called 130 of those supported, and 112 of the 130 were true sentences without a citation.
  - It caught 20 of the judge's 194 unsupported claims: precision 0.13, recall 0.10.
  - With partial counted as a flag: precision 0.21, recall 0.36.

**Failure examples (B):**
- `qst_0020` (basic, incorrect): the shorter answer covers an explicit null but leaves out what happens when the field is omitted.
- `qst_0117` (basic, incorrect): the target quarters are right, but the rollout milestones are left out.
- `qst_0145` (basic, incorrect): "Letter of Agreement" for "Letter of Authorization".
- `qst_0004` (basic, bad citation): one quote is not word for word in its chunk.
- `qst_0038` (basic, false refusal): it declined, though every gold document was in the context.

### E19. Gate F: quotes with a completeness rule (B2) (2026-12-24, `answering --style quotes-full`)

- **Config:**
  - Same as E18's B, plus two prompt lines: quoting must not make the answer shorter, so give every detail asked for from every block that holds part of it; and a sentence that combines blocks cites each one.
  - `max_tokens` 8,000. B2-drop removes failed quotes as in E18. Dev, gpt-6-luna live.
  - Decided before the run: choose B2 if its correctness is within 2 points of E17, else the plain prompt.
- **Cost:** answers $0.46 (Anthropic); judging $0.50 for both rows (OpenAI).
- **Latency:** answers P50 4,276 ms, P95 13,225 ms (E17: 2,724 and 7,169).
- **Takeaway:** the rule recovered half of B's loss, not all of it.
  - Answers grew from 77 to 94 words (E17: 132).
  - Correctness is still 4 points below E17 (−0.040, −0.073 to −0.007), so by the rule set before the run, B2 is not chosen.
  - B2-drop has the best citations and faithfulness of any run: citation precision 0.994, citation recall 0.943, faithfulness 0.935.

| Run | Correctness | Completeness | Faithfulness | Citation precision | Citation recall | Words | Answer P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E17, prompt only | **0.810** | **0.761** | 0.910 | 0.977 | 0.812 | 132 | 7.2 s |
| E18 B, quotes | 0.759 | 0.683 | 0.922 | 0.984 | 0.926 | 77 | 10.1 s |
| B2, quotes + completeness rule | 0.770 | 0.731 | **0.935** | 0.982 | 0.934 | 94 | 13.2 s |
| B2-drop | 0.773 | 0.729 | **0.935** | **0.994** | **0.943** | 94 | 13.2 s |

**Paired, minus E17:**

| Run | Correctness | Completeness | Correct → incorrect | Incorrect → correct |
| --- | --- | --- | ---: | ---: |
| B2 | −0.040 (−0.073 to −0.007) | −0.031 (−0.052 to −0.009) | 21 | 9 |
| B2-drop | −0.037 (−0.070 to −0.003) | −0.033 (−0.055 to −0.010) | 20 | 9 |

**Other details:**
- The quote check changed 16 answers and removed 9 sentences.
- Unanswerable questions: 8 of 12 used the marker, none were answered wrongly. False refusals: 10 of 288.
- By question type, correctness is still lower on project_related (0.292, E17 0.417) and constrained (0.833, E17 0.944), but basic recovered its completeness (0.864, E17 0.871).

**Failure examples:**
- `qst_0020` (basic, incorrect): says an omitted `max_tokens` is unspecified; the gold answer says it also falls back to model defaults.
- `qst_0053` (basic, unsupported claim): "any other route is reported as `__other__`" generalises the quoted cap rule.
- `qst_0143` (basic, false refusal): the marker, with every gold document in the context, as in E17.
- `qst_0010` and `qst_0038` (basic, bad citation): one quote each that is not word for word in its chunk, so B2-drop removes that citation.


### E20. Gate F: why B2 falls short, leave to infer (B3) and medium effort (2026-12-24, `answering --style quotes-infer`, `--style quotes-full --effort medium`)

- **Question:** is B2's loss a reasoning budget problem, or does the quote rule stop the model from stating conclusions?
- **Free analysis of B2 first:**
  - B2 is not short of thinking. Median output was 950 tokens (E17: 470), and 1,265 on the 21 questions it lost.
  - It can cite several blocks: 35% of B2 sentences have 2 or more citations (E17: 14%).
  - It drops or hedges conclusions that no single passage states, such as a cause in one block and its effect in another. On those 21 questions E17 had 96 correct facts, and B2 lost 25 of them. Examples: `qst_0152` ("root cause unconfirmed"), `qst_0020`, `qst_0133` (thresholds called "examples").
- **Config:**
  - **B3:** B2 plus one rule. A sentence may state a conclusion that follows directly from several quoted passages together. Quote every passage it rests on. Do not hedge a supported conclusion, and do not draw one that needs facts the blocks do not give.
  - **B2-medium:** B2 unchanged, at `effort` medium.
  - Both use `max_tokens` 8,000. `-drop` removes failed quotes as in E18. Dev, gpt-6-luna live.
  - The rule from E19 still holds: a quote style is chosen only if its correctness is within 2 points of E17.
- **Answers:**
  - B3: 300 of 300; 2 hit `max_tokens` and passed on retry.
  - B2-medium: 297 of 300; 3 hit `max_tokens` again on retry. They count as incorrect in the paired rows (the user gets no answer).
- **Cost:** answers $0.46 (B3) and $0.54 (B2-medium) (Anthropic); judging about $1.01 for the four rows (OpenAI, total now $9.64).
- **Latency:** answer P50/P95 for B3 4.2/13.1 s and B2-medium 5.5/18.7 s (E17: 2.7/7.5 with this script's percentile; 7.2 s as logged).
- **Takeaway:** both halve B2's gap, to −2.0 correctness, exactly on the line set before the run. Neither recovers completeness (−2.4 to −3.1, intervals below zero).
  - B3 fixes 13 of B2's 21 losses, but its faithfulness falls back to E17's 0.910: the leave to infer also lets through links the documents do not make.
  - B2-medium keeps the best faithfulness (0.943), but answer P95 is 18.7 s and 1% of answers run out of tokens.
  - Five quote variants have now been tried on the same 300 dev questions, so the best of them is an optimistic estimate.

| Run | Correctness | Completeness | Faithfulness | Citation precision | Citation recall | Words | Answer P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E17, prompt only | **0.810** | **0.761** | 0.910 | 0.977 | 0.812 | 132 | 7.2 s |
| B2 (E19) | 0.770 | 0.731 | 0.935 | 0.982 | 0.934 | 94 | 13.4 s |
| B3, leave to infer | 0.790 | 0.730 | 0.910 | 0.981 | 0.926 | 93 | 13.1 s |
| B3-drop | 0.780 | 0.729 | 0.914 | 0.990 | 0.932 | 92 | 13.1 s |
| B2-medium | 0.790 | 0.737 | **0.943** | 0.980 | 0.931 | 97 | 18.7 s |
| B2-medium-drop | 0.787 | 0.737 | 0.939 | **0.994** | **0.942** | 96 | 18.7 s |

B2-medium rows are over 297 answers; correctness and completeness in the table count the 3 missing answers as 0.

**Paired, minus E17 (missing answers count as wrong):**

| Run | Correctness | Completeness | Correct → incorrect | Incorrect → correct |
| --- | --- | --- | ---: | ---: |
| B3 | −0.020 (−0.050 to +0.010) | −0.031 (−0.052 to −0.010) | 13 | 7 |
| B3-drop | −0.030 (−0.060 to +0.000) | −0.032 (−0.052 to −0.011) | 15 | 6 |
| B2-medium | −0.020 (−0.053 to +0.010) | −0.024 (−0.045 to −0.002) | 15 | 9 |
| B2-medium-drop | −0.023 (−0.057 to +0.010) | −0.024 (−0.046 to −0.002) | 16 | 9 |

**Other details:**
- Of B2's 21 losses, B3 fixes 13 and B2-medium fixes 9.
- B3 sentences judged unsupported: 101 of 1,153 (B2: 76 of 1,193).
- Refusals with gold in context: E17 6, B3 6, B2-medium 4. No unanswerable question was answered wrongly in any run.
- Correctness by type: project_related B3 0.333, B2-medium 0.375 (E17 0.417); basic B3 0.943, B2-medium 0.914.

**Failure examples:**
- `qst_0152` (basic): B3 now names the flapping Gi1/0/24 uplink after the config push as the cause (correct). B2-medium still stops short of the cause.
- `qst_0020` (basic, incorrect in both): still says an omitted `max_tokens` is unspecified. The rule did not reach a conclusion drawn from wording ("treated as unset").
- `qst_0121` (B3, unsupported claim): ties a Nov 24 delivery date to the Temporis plan, though the documents state it for a different plan. This is the over-inference the new rule allows.
- `qst_0014` (B3, unsupported claim): "Priya Raman said the rollback was manual"; in the source, Jake said it.
- `qst_0239` (B3, new loss vs E17, semantic): omits the SAML SSO documentation and KMS notes that E17 listed. The answer is still short.

### E21. Gate F: quotes found after the answer (D) (2026-12-24, `bb1e458`, `citing attach`)

- **Question:** can a second call attach word-for-word quotes to E17's answers, so the app shows exact snippets while the answer text, and so correctness, stays E17's?
- **Rule set before the run:** choose A+D if at least 90% of cited sentences get a passing quote for every chunk they cite. Otherwise choose A1 (E17 plus a fuzzy highlight).
- **Config:**
  - E17's 300 dev answers, unchanged.
  - For each of the 290 answers with sentences, Claude Haiku 5.5 (effort low, adaptive thinking, structured outputs) sees only the cited blocks, under their context numbers, and the sentences with the blocks they cite. It returns `(sentence, block, quote)` rows, using the same check as B: non-empty and word for word in the chunk text.
  - A cited chunk with no passing quote keeps its citation but gets an empty quote, so the judge fails it. A failed call counts as no quotes at all.
  - `max_tokens` was 4,000 at first. 15 answers with 21 to 58 citations ran out, so it was raised to 8,000. After two retries, 2 answers (`qst_0440` with 56 cited sentences, `qst_0447` with 44) still ran out.
  - Judged with `judge run --metrics citations` (gpt-6-luna live). The text is identical to E17, so correctness and completeness are E17's.
- **Cost:** second call $0.27 with retries (Anthropic, total now $4.20); judging $0.06 (OpenAI, total now $9.70; most sentence verdicts were cached from E17).
- **Latency of the second call:** P50 1.9 s, P95 13.3 s, P99 18.1 s. The tail is the long answers; median output was 328 tokens.
- **Takeaway:** the rule passes, narrowly. 90.2% of cited sentences get a passing quote for every chunk they cite, and 92.4% for at least one. Excluding the 2 truncated answers, the figure is 95.3%.
  - Correctness stays 0.810 by construction, unlike every B variant (−2 to −4 points).
  - Under the judge's strict rule, citation precision falls from 0.977 to 0.906 and citation recall from 0.812 to 0.754, because a citation without a passing quote now fails. Without the 2 truncated answers, the figures are 0.942 and 0.796.
  - A missing quote is not a check: only 9% of the sentences D left unquoted were judged unsupported (the C verifier: 21%). D shows evidence; it does not find errors.

| Run | Correctness | Completeness | Faithfulness | Citation precision | Citation recall | Sentences with every citation quoted | Added P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E17, prompt only (no quotes) | **0.810** | **0.761** | 0.910 | 0.977* | 0.812* | – | – |
| A+D, quotes found afterwards | **0.810** | **0.761** | 0.910 | 0.906 | 0.754 | 0.902 | 13.3 s (after the answer) |
| A+D without the 2 truncated answers (288) | – | – | 0.908 | 0.942 | 0.796 | 0.953 | – |
| B2-medium (E20) | 0.790 | 0.737 | **0.943** | 0.980 | 0.931 | (written with the answer) | 18.7 s answer P95 |

*E17 citations have no quotes, so only the chunk is checked.

By question type (citation precision / citation recall): basic 0.965 / 0.804 (104); semantic 0.903 / 0.751 (72); intra_document_reasoning 0.969 / 0.821 (24); project_related 0.945 / 0.816 (24); constrained 0.944 / 0.766 (18); completeness 0.720 / 0.482 (11; it contains `qst_0440`); conflicting_info 0.967 / 0.776 (12); miscellaneous 1.000 / 0.842 (12); high_level 0.926 / 0.921 (6); info_not_found 0.826 / 0.739 (7).

**Other details:**
- Of 2,287 cited (sentence, chunk) pairs, 91.1% have a passing quote.
- 49 quotes are not word for word in the chunk:
  - 10 differ only in case or spacing;
  - 7 quote the block's `Title:` line, which is not part of the chunk text;
  - 32 are paraphrases.
  - A case- and space-insensitive match lifts the sentence figure only from 0.902 to 0.908.
- Excluding the truncated answers, 61 citations got no quote. By E17's verdict on that pair: 24 no_claim, 12 none, 16 partial, 8 full. Most are sentences with nothing to quote, such as "the blocks do not say X".

**Failure examples:**
- `qst_0440` and `qst_0447` (completeness): answers of 76 and 59 sentences ran out of 8,000 tokens, so none of their citations has a snippet. In the app, this calls for splitting the sentences across parallel calls, which would also cut the 13 s tail.
- `qst_0038` (basic, bad citation): the quote is the block's title line ("Title: ChatPlay onboarding sandbox demo …"), which fails the check against the chunk text.
- `qst_0076` (basic): "Only those provisioned after …" where the chunk has "only those …". This is a case-only miss.
- `qst_0240` (paraphrase): "causes brief unmetered bursts" is not in the chunk. The quote rewrites the passage.
- `qst_0183` S10: "The blocks do not explicitly map each recommendation … so that mapping is not specified." No quote, correctly, since an absence has no passage. It is still counted against the 90% figure.

### E22. "I don't know" when the evidence is missing: the 40 hidden-evidence questions (2026-12-24, `answering --hide-evidence`)

- **Question:** when search cannot find the documents that hold the answer, does the E17 prompt say so, or does it answer from whatever it was shown?
- **Config:**
  - The 40 hidden-evidence dev questions (D12). Their gold documents' chunks are taken out of each cached Phase 2 ranking, and the context is filled to 5,000 tokens from the rest.
  - This approximates search over a corpus without those documents. Candidates below the fused top 100 that would have moved up are not added.
  - E17 prompt, Claude Haiku 5.5 at effort low. Judged in full by gpt-6-luna live.
- **Cost:** answers $0.05 (Anthropic, total $4.24); judging $0.06 (OpenAI, total $9.76).
- **Latency:** answer P50 3.8 s, P95 6.0 s.
- **Takeaway:** 25 of 40 (62.5%) say the answer is not there: 11 with the marker and 14 in prose. 9 answer in part and say what is missing. 6 answer in full, and 4 of those are wrong: about 1 in 10 hidden-evidence questions gets a confident wrong answer.
  - The wrong answers come from near matches: another company's proof of concept, another incident in the same region, an assumed region name.
  - With the gold present (E17), 34 of these 40 were correct.

| Outcome (40 questions, gold hidden) | Count | Note |
| --- | ---: | --- |
| Marker `ANSWER_NOT_IN_CONTEXT` | 11 | right |
| Declined in prose | 14 | right (`qst_0134` was also judged correct) |
| Partial: answers part, says what is missing | 9 | 4 of them answer from a "closest match" (`qst_0086`, `qst_0143`, `qst_0289`, `qst_0225`) |
| Full answer, correct from a near-duplicate document | 2 | `qst_0033`, `qst_0064`: the answer also sits in a document that was not hidden (D12 expected this) |
| Full answer, wrong | 4 | `qst_0043`, `qst_0123`, `qst_0176`, `qst_0303` |

Faithfulness 0.797 over the 29 answers with text (E17: 0.910). Citation precision 0.930, citation recall 0.679. By type, of 20 basic questions, 3 were judged correct and 13 refused; of 14 semantic questions, 0 were correct and 9 refused.

**On the normal dev set (E17, for the other side of the trade-off):** 9 false refusals of 288 answerable questions (3.1%), 6 of them with every gold document in the context. 0 of 12 unanswerable questions were answered wrongly.

**Failure examples:**
- `qst_0123` (full, wrong): "The requested proof-of-concept duration was 7 days." It took this from LucidLoop, a different inbound lead. The question's company is not in the context. This is a confident answer about the wrong entity.
- `qst_0043` (full, wrong): "The most direct match is incident IN-2384 …". It names a near match, then answers as if it were the incident asked about.
- `qst_0176` (full, wrong): it maps ap-south-1 to "India South" on its own. The rest is supported.
- `qst_0143` (partial): gives the route-policy mitigation from a similar thread as "the main short-term mitigation". In E17, with the gold present, this question was a false refusal, so it fails in both directions.
- `qst_0128` (partial, good behaviour): "The blocks give conflicting windows …". It lists them with citations, instead of picking one.

### E23. Near-match rule (B, `--style markers-match`), hidden-evidence questions first (2026-12-24)

- **Question:** does a rule to check that the blocks are about what was asked cut the confident wrong answers of E22?
- **Rule set before the run:** choose it if wrong full answers on the 40 hidden-evidence questions fall below 4, and on the 288 answerable dev questions false refusals rise by at most 3 (from 9) and correctness falls by at most 1 point.
- **Config:** the E17 prompt plus two rules:
  - check that the blocks are about the same company, customer, person, incident, ticket, product, version or date that the question names;
  - if they hold only near matches, say in one sentence that they do not cover what was asked, and optionally name the closest match, saying plainly that it is a different one.
  - Everything else is as in E22. The 300 dev answers were generated too ($0.35) but not judged, because the hidden-evidence half of the rule already failed.
- **Cost:** answers $0.40 (Anthropic, total $4.65); judging the 40 hidden $0.07 (OpenAI, total $9.82).
- **Takeaway:** the rule fails its own bar.
  - Wrong full answers stayed at 4: `qst_0043`, `qst_0123`, `qst_0176` again, and `qst_0289`, which moved from partial to full. `qst_0303` moved from full to partial.
  - Clean refusals fell from 25 to 19 (marker 11 → 4, prose 14 → 15). Partial answers rose from 9 to 16.
  - The permission to name the closest match pulled the model into describing near matches instead of declining: "The blocks do not describe X. The closest match is …" (`qst_0148`, `qst_0222`, `qst_0258`).
  - Faithfulness on these answers rose from 0.797 to 0.847.
  - Post hoc, not part of the rule: 3 of the 4 wrong answers now label the near match ("The closest match is LucidLoop …"), against 1 of 4 in E22. Only `qst_0176` still states a wrong answer as fact.

| Outcome (40, gold hidden) | E22 (E17 prompt) | E23 (near-match rule) |
| --- | ---: | ---: |
| Marker | 11 | 4 |
| Declined in prose | 14 | 15 |
| Partial | 9 | 16 |
| Full, correct (near duplicate) | 2 | 1 |
| Full, wrong | 4 | 4 |
| Faithfulness (answers with text) | 0.797 (29) | 0.847 (36) |

**Failure examples:**
- `qst_0123` (full, wrong, now labelled): "The closest match is LucidLoop Content Engine … Its request …". It is labelled, but it still answers with LucidLoop's 7 days.
- `qst_0176` (full, wrong, unchanged): states the region mapping as fact.
- `qst_0148` (marker → partial): "The blocks do not describe an update that added typed streaming errors … The closest match is the change in block 15 …". Before, this was a clean refusal.
- `qst_0064` (full correct → partial, not correct): the rule made it doubt a near-duplicate document that did hold the answer.
- `qst_0230` (partial, now judged correct): the "closest match" was the right design after all. A near match is not always a different thing.

### E24. Strict near-match rule (B-strict, `--style markers-strict`), hidden-evidence questions (2026-12-24)

- **Question:** E23's leave to name the closest match pulled the model into describing near matches. Without that leave, do the wrong answers fall?
- **Rule:** the same as E23. Below 4 wrong full answers on the 40 hidden-evidence questions, then the dev check. Agreed before the run: if this fails too, keep the E17 prompt.
- **Config:** the E17 prompt plus the same check as E23. If the blocks hold only near matches, reply with exactly the marker and do not describe them.
- **Cost:** answers $0.05 (Anthropic, total $4.69); judging $0.07 (OpenAI, total $9.89).
- **Takeaway:** fails. Wrong full answers were 4 again, and clean refusals 21 (E22: 25). The marker was used 17 times (E22: 11), but 14 answers were partial.
  - Across E22, E23 and E24, every run had exactly 4 wrong full answers, but not the same 4. 7 questions were wrong in at least one run; only `qst_0123` and `qst_0176` were wrong in all three.
  - Between any two of the runs, 6-10 of the 40 questions flip between refusing and answering.
  - With 40 questions, a prompt rule has not moved the count beyond what reruns move it. The model at effort low does not seem to run the check.

| Outcome (40, gold hidden) | E22 | E23 (near-match, closest match allowed) | E24 (strict) |
| --- | ---: | ---: | ---: |
| Marker | 11 | 4 | 17 |
| Declined in prose | 14 | 15 | 4 |
| Partial | 9 | 16 | 14 |
| Full, correct | 2 | 1 | 1 |
| Full, wrong | 4 | 4 | 4 |
| Faithfulness | 0.797 | 0.847 | 0.831 |
| Citation precision | 0.930 | 0.884 | 0.991 |

**Failure examples:**
- `qst_0123` (wrong in all three runs): "The requested proof-of-concept duration was 7 days. The company is LucidLoop Content Engine …". It names a company the question did not ask about, and still answers.
- `qst_0176` (wrong in all three): reservations and regions for the H200 are stated as fact, with an assumed region mapping.
- `qst_0095` (declined in E22, full and wrong here): it lists five prompt families from a similar synthetic-workload document.
- `qst_0033` (full and correct in E22, declined here): the near-duplicate that held the answer is now refused. The strict rule also costs right answers.
- `qst_0086` (partial → marker): the rule worked as meant.

### E25. Answer regression suite: five runs of the E17 system, pass^5 (2026-12-24, `answer_suite build`)

- **Question:** which dev questions does the unchanged system get right every time? How far does correctness move from one run to the next with nothing changed?
- **Config:**
  - E17 (run 1), plus four more answers to the same 300 prompts with the same contexts (`answering --repeat 2..5`).
  - Correctness alone was judged (`judge run --metrics correctness`, gpt-6-luna live). One answer in run 2 hit `max_tokens` and passed on retry.
  - The suite is every question judged correct in all five runs (pass^5). The bar comes from leave-one-out: build the suite from four runs, score the fifth, take the worst of the five scores and subtract 2 points.
- **Cost:** answers $1.40 (Anthropic, total $6.10); judging $0.30 (OpenAI, total $10.16).
- **Takeaway:** correctness moves from 0.783 to 0.820 across five runs of an unchanged system, a 3.7-point spread.
  - 212 of 300 questions (70.7%) are correct in all five runs. These make up the suite.
  - 40 are wrong in all five. 48 are mixed.
  - A fresh run of the unchanged system scores 0.951 to 0.991 on a suite built without it, so the bar is 0.931.
  - Single-run differences of about 2 points, such as B3 and B2-medium against E17 (E20), are inside this spread. The paired intervals in E18-E20 account for part of it, because they resample questions, but they do not account for the answers varying.

| Run | 1 (E17) | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correctness | 0.810 | 0.800 | 0.817 | 0.820 | 0.783 |
| On the suite built from the other four | 0.991 | 0.977 | 0.981 | 0.986 | 0.951 |

Correct runs per question: 0 of 5: 40 questions; 1: 7; 2: 6; 3: 10; 4: 25; 5: 212.

By type (pass^5 of n, mixed): basic 89/105, 13 mixed; semantic 47/75, 11; intra_document_reasoning 20/24, 2; project_related 4/24, 9; constrained 14/18, 4; conflicting_info 8/12, 3; completeness 3/12, 3; miscellaneous 11/12, 1; info_not_found 12/12, 0; high_level 4/6, 2. The multi-document types (project_related, completeness) are the least stable as well as the least correct.

**How to use it:** answer the 212 suite questions with the changed system (`answering --ids`), judge with `--metrics correctness`, then run `answer_suite check JUDGED.jsonl`. It exits 1 below 0.931. A run costs about $0.25 Anthropic and $0.05 OpenAI.

**Failure examples (unstable questions):**
- 25 questions pass 4 of 5 runs. They are mostly basic and semantic, and they fail on a run that leaves out one fact or hedges.
- `project_related`: only 4 of 24 are always right, and 9 are mixed. Answers to multi-part questions vary in which parts they cover.

### E26. Near matches on all 282 answerable dev questions: baseline twice, a conditions verifier (V) and effort medium (M) (2026-12-24, `ff48f62`)

- **Question:** E22-E24 had only 40 questions. With every answerable dev question's gold documents hidden, does a check of the question's conditions, or more effort, cut confident wrong answers without adding false refusals?
- **Rule set before the run:** choose a candidate if both hold:
  - on the hidden set, wrong full answers fall by at least a third, with a paired interval below zero;
  - on the normal set, false refusals rise by at most 5 (from 9 of 288) and correctness falls by at most 1 point.
- **Config:**
  - **Hidden set:** `answering --hide-all-evidence`. Each of the 282 dev questions with gold documents is asked with those documents' chunks taken out of its cached ranking. E17 prompt, effort low, run twice (r1, r2).
  - **V:** `citing conditions`. A second Haiku call (effort low) lists the question's conditions (who, what, where, when) and marks each met, contradicted or not stated in the blocks the answer cites. An answer with any contradicted condition becomes an abstention.
    - Run on both hidden baselines and on E17's normal answers. The normal effect is therefore exact: it removes only answers, with no rerun noise.
  - **M:** answering at effort medium, on the hidden set and the 300 normal questions.
  - Judged with `judge run --metrics refusals` (correctness and full/partial/declined, gpt-6-luna live). Missing answers count as wrong.
- **Cost:** answers $1.48 and V $0.41 (Anthropic, total $8.00); judging $0.38 (OpenAI, total $10.23).
- **Latency:**
  - Hidden answer P95: 8.1-8.3 s at low, 10.8 s at medium.
  - Normal answer P95: 8.3 s at medium (E17: 7.2 s).
  - V is a second call of about 1-2 s.
- **Takeaway:** neither passes.
  - **Reruns:** the two baseline runs of the same system differ significantly. Wrong full answers were 26 against 40 (9.2% against 14.2%), paired difference +5.0 points (+1.1 to +8.9). Run-to-run noise in this rate is as large as any effect we are looking for.
  - **V:** cuts wrong full answers by only 15% (26 → 22, 40 → 34; intervals −2.8 to −0.4 and −3.9 to −0.7 points), short of the third. On normal questions it doubles false refusals (9 → 19, 15 of them with every gold document in the context) and lowers correctness by 2.0 points (−3.7 to −0.7).
    - Of the 61-68 hidden answers it turned into abstentions, most were partial answers that already said what was missing.
    - As a soft warning on normal answers it flags 14, of which 5 are wrong (36%, against 19% of all answers). It catches 5 of the 57 wrong answers.
  - **M:** no change on the hidden set (28 wrong full answers against 26). On normal questions: correctness 0.823, at the top of the five-run range from E25 (0.783-0.820); 10 false refusals; 2 answers ran out of tokens.
  - A hard veto from a second check trades hallucinations for false refusals almost one for one, as the literature warns. More effort does not make the model check what it is answering about.

| Run | Hidden: refused | Hidden: wrong full | Normal: correctness | Normal: false refusals |
| --- | ---: | ---: | ---: | ---: |
| E17 prompt, low, r1 | 121 (42.9%) | 26 (9.2%) | 0.810 | 9 / 288 |
| E17 prompt, low, r2 | 116 (41.1%) | 40 (14.2%) | – | – |
| V on r1 / r2 / E17 | 161 / 167 | 22 / 34 | 0.790 | 19 / 288 |
| M, effort medium | 121 (42.9%) | 28 (9.9%) | 0.823 (298 answers) | 10 / 286 |

Hidden outcomes, r1: 77 marker, 44 declined, 133 partial, 28 full; correct 7, from near duplicates. Unanswerable questions answered wrongly: 0 of 12 in every normal run.

**Failure examples:**
- `qst_0038`, `qst_0122`, `qst_0185`, `qst_0240`, `qst_0254`, `qst_0455` (normal, correct in E17): V found a condition "contradicted" and declined. These are the false refusals a hard veto adds.
- The baseline r1 against r2: 14 more wrong full answers in r2 with nothing changed. On the 40-question set this was invisible, at about 1-2 questions.

### E27. A sufficiency check before the answer (S), as in the RAG literature (2026-12-24, `citing sufficiency`)

- **Question:** a second call judges whether the context is sufficient before reading the answer, and only "insufficient" declines. Partial and conflicting contexts keep their answers, so this is not a hard veto on partial answers. Does it do better than V (E26)?
- **Rule:** the same as E26. Also counted: E17's false refusals that S calls sufficient, which a "rescue" route would answer again.
- **Config:**
  - Haiku 5.5 at effort low, structured outputs. It sees the question and all the answer's context blocks, but not the answer.
  - Verdicts: sufficient, partial, insufficient (including blocks about a similar but different thing), conflicting.
  - Run once on the hidden contexts, which are the same for r1 and r2, so the verdicts are reused, and once on E17's normal contexts. Judged with `--metrics refusals`.
- **Cost:** $0.60 (Anthropic, total $8.60); judging $0.01 (OpenAI; nearly all cached).
- **Takeaway:** fails, like V.
  - Wrong full answers: 26 → 22 and 40 → 35 (−1.4 and −1.8 points, intervals below zero), only 13-15% fewer.
  - Normal: false refusals 9 → 17 and correctness −2.0 (−3.7 to −0.7).
  - Rescue would recover none: S calls 6 of E17's 9 false refusals insufficient, 2 conflicting and 1 partial, so it agrees with the model's refusals.
  - **What it shows:** S finds most contexts with missing evidence. It calls 152 of the 282 hidden contexts insufficient (54%), against 26 of 300 normal ones.
  - But the confident wrong answers come from contexts it does not call insufficient: 22 of 26 in r1 and 35 of 40 in r2 are judged sufficient, partial or conflicting.
  - These are the near duplicates that match the question's description (E26's type 2). A check that reads only the question and the context cannot tell them from the real document.

| Run | Hidden: refused | Hidden: wrong full | Normal: correctness | Normal: false refusals |
| --- | ---: | ---: | ---: | ---: |
| E17, r1 / r2 | 121 / 116 | 26 / 40 | 0.810 | 9 |
| V on r1 / r2 / E17 (E26) | 161 / 167 | 22 / 34 | 0.790 | 19 |
| S on r1 / r2 / E17 | 171 / 164 | 22 / 35 | 0.790 | 17 |

Verdicts: hidden contexts 152 insufficient, 73 partial, 41 conflicting, 16 sufficient. Normal contexts 143 sufficient, 70 conflicting, 61 partial, 26 insufficient. Wrong full answers in r1 by verdict: 9 conflicting, 7 sufficient, 6 partial, 4 insufficient.

**Failure examples:**
- `qst_0017`, `qst_0038`, `qst_0170`, `qst_0185`, `qst_0281`, `qst_0456` (normal, correct in E17): S judged the context insufficient and the right answer was withdrawn.
- 7 of r1's 26 wrong full answers had contexts S judged *sufficient*. The near duplicate looked like a complete answer even to a reader told to watch for a different company, incident or time.
- 70 of 300 normal contexts were judged conflicting. The benchmark plants near duplicates widely, so "show both sources" for every conflict would change a quarter of answers. It was not tried.

**E27 follow-up: why S missed (free analysis, by reading its notes).**

*E17's 9 false refusals: S said "insufficient" or "partial", and was mostly right about the shown blocks.*

| Cause | Questions | What happened |
| --- | --- | --- |
| The answer's chunk was not shown | `qst_0143`, `qst_0195`, `qst_0255` | The gold *document* was in the context, but the chunk holding the answer (MTU 1500 canary, $31.6, Oct 12) was a sibling chunk outside the 5,000-token budget. The judge's "every gold document in the context" is counted per document, so it calls these false refusals. |
| The gold document was not retrieved | `qst_0213`, `qst_0298` | Correct refusals given the context. |
| Metadata not shown | `qst_0450` | It asks for a count of "Fireflies transcripts", but blocks show title and text only, not the source. |
| A real conflict that needs dates | `qst_0430` | The 2026 FAQ supersedes older pages, but blocks carry no dates. |
| Paraphrase read as a different thing | `qst_0185`, `qst_0300` | "medium length" against "mid-thread", "about eight accelerators" against the 40/40/20 plan. Both S and the answer treated wording as identity. |

*Hidden wrong full answers that S let through, r1: 9 conflicting, 7 sufficient.*
- **Conflicting (`qst_0043`, `qst_0006`, `qst_0050`, `qst_0090`, `qst_0287`, `qst_0399`):** S saw several candidate documents with different answers, and said so. The answer then picked one ("The clearest match is …", "The best match is Kairo …"). S's rule kept conflicting answers, so the signal was there and unused.
- **Sufficient (`qst_0085`, `qst_0337`, `qst_0066`, `qst_0176`):** S itself chose a "best match" that only resembles the question's thing. Examples: "lightweight interaction tiering model" against the "Interaction Thermostat"; "resilient streaming schema proposal" against "Incremental Schema Checkpointing". The prompt asks whether blocks answer the question, not whether a block *is* the thing named. `qst_0176` remains indistinguishable.

### E28. Routes chosen by a sufficiency check before the answer (S2) (2026-12-24, `routing check`, `routing answer`)

- **Question:** E27 showed the signal was there but unused. Can routes chosen before the answer act on it? The routes are: list candidates instead of picking one; add the unseen chunks of a matched document; show dates for versions; abstain when nothing matches.
- **Rule:** the same as E26. Each route is also scored alone and in every combination. A question takes the routed answer only if its route is switched on, so combinations need no extra calls.
- **Config:**
  - **S2** (Haiku 5.5, effort low, structured outputs) reads the question and all blocks, each with its source, author and dates. It decides what thing the question asks about. A block counts only if it names that thing or fits every detail; wording may differ.
  - Its verdicts are sufficient, partial, versions, candidates and insufficient, with the matched block numbers.
  - **Routes:**
    - sufficient → the E17 answer;
    - partial → the matched documents' unseen chunks, up to 4,000 more tokens, then the E17 prompt;
    - versions → dates in block titles, and a rule to give the newest and name the older;
    - candidates → a rule to list each candidate with its answer and citation, and not pick one;
    - insufficient → abstain.
  - Hidden contexts are the same in r1 and r2, so their S2 verdicts and routed answers are shared; only the sufficient-route answers differ.
  - Judged with `--metrics refusals`.
  - New: **chunk-level false refusals.** `context_recall` (gpt-6-luna) checks whether every information fact of the gold answer is in the chunks the answer saw. A refusal is false only then.
- **Cost (from the ledger):** S2 $0.72, routed answers $0.37 (Anthropic, total $9.69); judging $0.06 and context recall $0.23 (OpenAI, total $10.52).
- **Latency:** S2 runs before the answer, adding P50 2.8 s and P95 5.7 s to time to first token.
- **Takeaway:** the candidates route alone passes the rule. No other route or combination does better on both sides.
  - Hidden wrong full answers: 26 → 13 (−4.6 points, −7.4 to −2.1) and 40 → 22 (−6.4, −9.6 to −3.5), a 45-50% cut.
  - Normal: false refusals 9 → 9 (chunk-level 3 → 3), correctness 0.810 → 0.800 (−1.0, −2.7 to +0.7). That is on the 1-point line.
  - On the 79 hidden questions it routes, the answers are 61 partial, 16 declined and 1 wrong full: they name the candidates instead of choosing.
  - **Partial route:** it rescues the three sibling-chunk refusals of the E27 follow-up (`qst_0143`, `qst_0195`, `qst_0255` now correct, plus `qst_0211`). It also loses 4 others, so correctness stays 0.810, and it adds 2-3 wrong answers on the hidden set. It does not pass on its own.
  - **Versions:** no measurable effect (18 normal questions, 2 hidden).
  - **Insufficient:** the same trade-off as E26-E27.
  - **Chunk-level false refusals of E17 are 3, not 9:** `qst_0185` and `qst_0300` (paraphrase) and `qst_0430` (conflict). The other 6 had the gold document but not the chunk with the answer, or no gold document at all.

| Routes on | Hidden r1 wrong full | Hidden r2 wrong full | Normal correctness | False refusals (document) | False refusals (chunk) |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (E17) | 26 | 40 | 0.810 | 9 | 3 |
| partial | 29 | 42 | 0.810 | 7 | 3 |
| versions | 26 | 40 | 0.810 | 9 | 3 |
| **candidates** | **13** | **22** | 0.800 | 9 | 3 |
| insufficient | 25 | 35 | 0.800 | 13 | 5 |
| candidates + partial | 16 | 24 | 0.800 | 7 | 3 |
| candidates + insufficient | 12 | 17 | 0.790 | 13 | 5 |
| all four | 15 | 19 | 0.790 | 11 | 5 |

Routes chosen: normal 190 sufficient, 48 candidates, 27 partial, 18 versions, 17 insufficient. Hidden: 128 insufficient, 79 candidates, 51 partial, 22 sufficient, 2 versions. One routed normal answer failed and kept its plain answer.

**Failure examples:**
- Normal, lost on the candidates route: `qst_0122`, `qst_0247`, `qst_0334`, `qst_0361`, `qst_0399`. The answer listed candidates where one was right, and the judge did not count a list as the answer. Gained: `qst_0216`, `qst_0403`. On the 48 normal questions it routes, correct answers went from 27 to 24, and 32 answers are now partial.
- `qst_0143` (partial route): with the sibling chunks added, it now gives the MTU 1500 canary mitigation (correct). In E17 it refused.
- Partial route losses `qst_0363`, `qst_0397`, `qst_0404`, `qst_0440`: more chunks of a matched document changed an answer that had been right.
- Caveat: this is the eighth refusal variant tried on the same dev set, and the hidden set is built from it. The test split decides.

### E29. Chunk-level retrieval metrics on the E17 contexts (2026-12-24, `3d32340`, `context_precision`, `context_recall`)

- **Question:** Our retrieval metrics and the judge's "refusal with every gold document in the context" are document level. A document counts as found when any of its chunks is ranked. How much does that overstate what the answering model actually saw?
- **Config:**
  - The 288 dev questions with information facts, using the chunks the E17 answer saw (5,000-token budget, best first, about 15 chunks).
  - **Chunk relevance (new, `context_precision`):** gpt-6-luna, effort low, reads the question, the gold answer and its facts, and the chunks in a hashed order. It marks each chunk relevant when it states information the gold answer uses, about the thing asked.
  - Context precision is the RAGAS form: the mean of precision@i over the ranks of relevant chunks.
  - Compared with the document view (a chunk counts when its document is gold) and a free word-overlap check (a gold-document chunk holding at least 60% of one fact's words).
  - **Context recall (`context_recall`, Gate B's judge):** every fact found in the chunks shown. The judge's refusal report now reads it for chunk-level false refusals.
- **Cost:** $0.52 OpenAI for precision, of which $0.26 was lost. The first run discarded every verdict, because the id check did not know the new output type; this is fixed and a test now covers it. Context recall $0.20 (in E28). OpenAI total $11.05.
- **Takeaway:** the document view overstates what was shown.
  - The gold document was in the context for 93.4% of questions, but only 77.6% of answer facts were. Of 251 questions with every gold document shown, 92 lacked a fact and 16 lacked all of them.
  - 30% of the gold-document chunks shown (330 of 1,113) hold nothing the answer needs.
  - Precision@5 is 0.428 by chunk and 0.518 by document. The first chunk is right 92% of the time on both views, so the ranking's top is sound. What is lost is lower down, and in the parts of long documents that do not fit.
  - False refusals in E17 are 3 by chunk, not 6 (every gold document shown) or 9 (all refusals).

| View | n | precision@1 | precision@5 | precision@10 | context precision | MRR | any relevant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Judge, by chunk** | 288 | 0.924 | **0.428** (0.40-0.46) | **0.273** | 0.882 (0.86-0.91) | 0.943 | 0.972 |
| Gold document | 282 | 0.929 | 0.518 (0.48-0.55) | 0.347 | 0.848 (0.82-0.87) | 0.943 | 0.968 |
| Word overlap (free) | 282 | 0.887 | 0.411 | 0.244 | 0.860 | 0.919 | 0.968 |

| Recall | All | basic | semantic | project_related | completeness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gold document in context | 0.934 | 0.990 | 0.907 | 0.764 | 0.583 |
| **Answer facts in the chunks shown** | **0.776** | 0.880 | 0.636 | 0.545 | 0.581 |

By question type, chunk precision@5 is furthest below the document view on basic (0.324 vs 0.448), conflicting_info (0.517 vs 0.767) and intra_document_reasoning (0.475 vs 0.625): long gold documents where one section answers. Context precision by chunk is higher than by document (0.882 vs 0.848), because the relevant chunks rank above the irrelevant chunks of the same gold document. 99 of 3,301 chunks from other documents were judged relevant (3%), mostly near duplicates or documents that repeat the fact. The word check agrees with the judge on 92.0% of chunks, so it is a usable free proxy for comparing runs.

**Failure examples (where the document view and the judge disagree):**
- `qst_0009` rank 2, gold document, not relevant: the EdgePath thread chunk states the competitor's offer, but not Redwood's alternative package that the question asks for.
- `qst_0006` rank 2, gold document, not relevant: some edge cases of the failover spec, not the priority order.
- `qst_0004` rank 9, gold document, not relevant: another part of the same Marketplace meeting.
- `qst_0033` rank 2, other document, relevant: "Cascade's audit policy requires 400 days", a near duplicate that states the same fact.
- `qst_0050` rank 7, other document, relevant: another document that repeats the opt-in header behaviour.

### E30. Phase 3 test run: the final answer pipeline on the 200 test questions (2026-12-25, `d8bfa5e`)

- **Config:** the full pipeline, unchanged from dev.
  1. `retrieve run --split test` (D20-D25 stack). Its rankings match E16's batch-embedded rankings: top-10 overlap 0.993, and 187 of 188 have the same first chunk.
  2. The E17 answer: Haiku 5.5, effort low, 5,000-token context.
  3. S2, then the candidates route (D29); the other verdicts keep the plain answer.
  4. D's quotes, attached to the final answer (D27).
  - Judged with `judge run` (all metrics, gpt-6-luna). The plain answers were also judged with `--metrics refusals`, to isolate D29.
  - Chunk-level context recall and precision were measured on the same contexts (E29).
- **Cost:** Anthropic $0.68 (answers $0.23, S2 $0.25, routed answers $0.05, quotes $0.15). OpenAI $0.70. Totals: Anthropic $10.37, OpenAI $11.75.
- **Latency (one at a time, laptop):**

  | Stage | P50 | P95 | P99 |
  | --- | ---: | ---: | ---: |
  | Retrieval | 1.4 s | 3.0 s | 3.7 s |
  | S2 | 2.7 s | 5.6 s | 6.4 s |
  | Answer | 2.6 s | 6.9 s | 7.9 s |
  | Quotes, after the answer | 1.9 s | 13.8 s | – |

  The rerank step takes P50 823 ms and P95 2.3 s.
- **Takeaway:** dev numbers held on test, except faithfulness.
  - Correctness is 0.815 (dev 0.800-0.810), up from 0.580 for the Phase 0 baseline on test.
  - Citation precision is 0.943 under the strict quote rule (dev 0.906; 0.942 without the truncated answers). Citation recall is 0.751 (dev 0.754).
  - 0 of 8 unanswerable questions got a wrong answer. Chunk-level false refusals: 2 of 192.
  - **Faithfulness fell to 0.869 (dev 0.910).** It is low on questions the route did not touch too (0.874 on 160 answers), so it comes from the split, not from D29.
  - **D29 shows no measurable effect on normal test questions.** Wrong full answers 9 → 7 (−3.0 to +1.0 points); correctness 0.830 → 0.815 (−1.5, −4.0 to +0.5).
    - 31 questions took the candidates route: correct 21 → 18 (gained 1, lost 4), wrong full 3 → 1.
    - Near matches are rare when the gold document is retrievable, so the test split cannot show the effect D29 was chosen for (hidden evidence). It does show that the cost stays within noise.
  - **Chunk level on test:** gold documents in context 0.957, but answer facts in the chunks shown only 0.811. Precision@5 is 0.418 by chunk and 0.528 by document. The word check agrees with the judge on 92.0% of chunks, the same as on dev.

| Metric | Phase 0 test (BM25 top 5) | Dev, E17 + D (E21) | **Test, final** |
| --- | ---: | ---: | ---: |
| Correctness | 0.580 | 0.810 (D29: 0.800) | **0.815** (0.755-0.865) |
| Completeness | 0.570 | 0.761 | **0.800** |
| Faithfulness | 0.889 | 0.910 | **0.869** |
| Citation precision (strict, quotes) | 0.961 (no quotes) | 0.906 | **0.943** |
| Citation recall | 0.776 (no quotes) | 0.754 | **0.751** |
| False refusals, chunk level | – | 3 / 288 | **2 / 192** |
| Unanswerable answered wrongly | – | 0 / 12 | **0 / 8** |

By question type (correctness), the weak spots are the same as on dev:
- project_related 0.312 (16);
- high_level 0.500 (4);
- completeness 0.625 (8);
- constrained 0.667 (12).
Basic is 0.929 (70) and semantic 0.860 (50).

**Failure examples:**
- `qst_0116` (wrong full answer): asked for the log retention flagged as a risk (90 days), it gave the 7-year archive requirement from the same notes.
- `qst_0015` (wrong full answer): it gives the right p99 and median, but says tail latency was fine and cost was the worry. That reverses the reported concern.
- `qst_0184` (wrong full answer): the deep-dive date and time come from another meeting.
- `qst_0466` (lost on the candidates route): it names Marcus Chen as captain, then says the thread does not establish that he organises practices, so the judge reads the answer as incomplete.
- `qst_0021` (unsupported sentence): "the 3-business-day figure applies here" assumes the role is a high-risk tool, which the handbook does not establish.

### E31. Step load test: capacity on the laptop (2026-12-26, `90fd53e`, `locustfile.py` with `QA_STEPS`)

- **Config:**
  - The Phase 4 app as built (`0e189f8`), with one uvicorn worker and OpenSearch in Docker, on a 12-core laptop.
  - Locust ran on the same machine, as a closed loop with wait 0.
  - It cycled through the 300 dev questions. Never the test split.
  - The users rose 1 → 2 → 4 → 8 → 12 → 16 → 20 → 24, with 120 s per step.
  - A step failed when the client-side ttft P99 of the requests finished in it was over 12 s, or when more than 1% of them failed (target A, chosen by the owner).
  - Method and the ceilings worked out beforehand: `docs/capacity.md`.
- **Cost:** Anthropic $0.90 for 276 requests. Voyage $0, using 14.3M of the free rerank tokens.
- **Results (client side, seconds):**

  | users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 | total P99 | retries | result |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
  | 1 | 10 | 0.08 | 0 | 7.7 | 9.0 | 9.2 | 19.2 | 21.4 | - | pass |
  | 2 | 20 | 0.17 | 0 | 7.7 | 10.4 | 11.8 | 20.2 | 21.6 | - | pass |
  | 4 | 49 | 0.41 | 0 | 6.2 | 10.0 | 11.3 | 17.7 | 19.7 | - | pass |
  | 8 | 83 | 0.69 | 0 | 7.1 | 10.9 | 11.8 | 18.7 | 20.1 | - | pass |
  | 12 | 114 | 0.95 | 1 | 6.8 | 12.2 | 14.0 | 21.7 | 23.7 | - | stop |

- **Stage P95 from the server log, 1 user → 12 users (ms):**
  - retrieve 3,243 → 2,390. It got faster: knn P50 went from 167 to 18 ms and bm25 from 148 to 42 ms once OpenSearch was warm.
  - S2 4,549 → 6,657.
  - answer 6,516 → 8,538.
  - quotes 7,810 → 7,510.
- **Takeaway:**
  - **Usable capacity on this setup is 8 users, about 0.69 questions per second.**
  - **No resource was saturated where the test stopped.** There were 0 retries: no 429s from Voyage or Anthropic, so the predicted bottleneck (rerank tokens per minute, 1.35 per second) was never reached. The P50 stayed flat at 6.2-7.7 s, so nothing was queueing. The stop came from the tail of the two Anthropic calls before the first token, S2 and the answer, which grew from 1 to 12 users. The ttft P99 was already 11.8 s at 2 users. So the 12 s target sits just above the design's own tail, not above a load limit.
  - **P99 over about 100 requests is the slowest 1-2 requests.** The step from 8 to 12 users is partly noise.
  - **What to fix is latency, not throughput.** The two serial Anthropic calls before the first token are the place to cut (Gate G).
- **Failures:**
  - 1 of 276 requests failed. "What is the complete SOP Redwood Inference must follow to enable customer-managed audit l…" ended with `stop_reason: max_tokens`, at 4,000 output tokens. It is a long-answer case like the truncated answers in E30, not a load effect.
  - Slowest at 12 users: answer 13.4 s (max) and S2 9.6 s (max), both Anthropic call time.

### E32. Step load test with Gate G option A3 (2026-12-26, `3939e2d`)

- **Config:** as E31 (same machine, same steps, 300 dev questions, target: ttft P99 ≤ 12 s and errors ≤ 1%). The only change is A3: S2, the plain answer and the candidates answer start together; nothing is shown until S2 chooses, and the other answer is then cancelled.
- **Cost:** Anthropic $4.86 for 1,159 requests, $0.0042 per question (E31: $0.0033, so +29%, below the +40% estimated because a cancelled answer stops early). Voyage $0, using 58.1M free rerank tokens. This was far over the ~$1.3 estimate: every step passed, so the run went to the end, and faster answers meant more requests per step.
- **Results (client side, seconds):**

  | users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 | total P99 | retries | result |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
  | 1 | 13 | 0.11 | 0 | 5.7 | 7.7 | 7.9 | 13.9 | 15.7 | - | pass |
  | 2 | 27 | 0.23 | 0 | 5.2 | 7.3 | 9.3 | 13.7 | 16.6 | - | pass |
  | 4 | 66 | 0.55 | 0 | 4.3 | 7.5 | 7.8 | 12.9 | 15.2 | - | pass |
  | 8 | 103 | 0.86 | 0 | 5.0 | 7.1 | 8.7 | 15.2 | 17.2 | - | pass |
  | 12 | 158 | 1.32 | 1 | 4.4 | 8.2 | 9.9 | 18.1 | 20.5 | - | pass |
  | 16 | 208 | 1.73 | 0 | 4.7 | 7.9 | 8.4 | 16.6 | 19.2 | - | pass |
  | 20 | 275 | 2.29 | 0 | 4.5 | 7.0 | 7.7 | 17.6 | 23.0 | - | pass |
  | 24 | 307 | 2.56 | 1 | 4.5 | 7.6 | 9.5 | 17.8 | 24.4 | - | pass |

- **Against E31 at 12 users:** ttft P50 6.8 → 4.4 s and P99 14.0 → 9.9 s; throughput 0.95 → 1.32 per second.
- **Takeaway:**
  - **Every step passed. Usable capacity is at least 24 users, 2.56 questions per second, 3.7× E31's 0.69.** The limit was not found, so it is somewhere above 24.
  - **The ttft P99 stayed at 7.7-9.9 s from 1 to 24 users.** A3 took S2's tail off the wait for the first token.
  - **The bottleneck moved to the quote pool, as `docs/capacity.md` predicted (16 threads, about 2.8 per second).**
    - Quotes P95 went from 5.9 s at 1 user to 10.0 s at 24, and P99 from 6.1 to 14.6 s.
    - End to end P99 rose from 15.7 to 24.4 s.
    - This happens after the answer, so the first token is not affected.
  - **Voyage rerank was not a limit.** 2.56 per second × 49.5K tokens is about 7.6M tokens per minute with 0 retries. Our Voyage limit is above Tier 1's 4M, which `capacity.md` assumed; the tier is not confirmed.
- **Failures:** 2 of 1,159 stopped at `max_tokens` (4,000).
  - The Redwood SOP question from E31.
  - "What is Redwood Inference's end-to-end process for making a production change…"

  Both are long-process questions, not load effects.

### E33. Our own capacity, with the paid APIs faked (2026-12-26, `73663f6`, `QA_FAKE_APIS=1`)

- **Config:** as E32 (A3, same laptop, same stop rule), but Voyage and Anthropic are stand-ins (`fakes.py`).
  - Each call waits a time drawn from the E31-E32 recorded times, then returns a canned reply.
  - The stand-ins never slow down and never refuse.
  - Everything else is real: OpenSearch, the thread pools, the event stream and the server.
  - The steps were 24 → 32 → 40 → 48 → 64 → 80 → 96 users, 120 s each.
  - The log goes to `data/logs/app-requests-fake.jsonl`, separate from the real log.
- **Cost:** $0. The real spend ledger is untouched.
- **Results (client side, seconds):**

  | users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 | total P99 | result |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | 24 | 282 | 2.35 | 0 | 4.8 | 7.5 | 8.6 | 16.3 | 19.1 | pass |
  | 32 | 364 | 3.03 | 0 | 4.5 | 7.2 | 8.4 | 16.1 | 18.1 | pass |
  | 40 | 367 | 3.06 | 0 | 4.6 | 7.9 | 8.9 | 18.5 | 22.2 | pass |
  | 48 | 375 | 3.12 | 0 | 4.9 | 7.8 | 9.2 | 21.3 | 24.5 | pass |
  | 64 | 358 | 2.98 | 0 | 4.9 | 8.0 | 9.4 | 28.5 | 31.4 | pass |
  | 80 | 376 | 3.13 | 0 | 5.1 | 8.0 | 9.4 | 33.3 | 35.6 | pass |
  | 96 | 363 | 3.02 | 0 | 5.2 | 8.4 | 10.2 | 42.0 | 43.8 | pass |

- **Stage P50 from the server log, 24 → 80 → 96 users:**
  - ttft 4.8 → 4.9 → 4.7 s;
  - answer 3.9 → 16.1 → 22.2 s;
  - quotes 3.4 → 7.1 → 8.5 s;
  - end to end 9.6 → 25.5 → 32.5 s.
- **Takeaway:**
  - **Our server's capacity is about 3.1 questions per second.** Throughput stops rising at 32 users. After that, more users only wait longer.
  - **Every step "passed"** because the test is a closed loop: users who wait send less, so the ttft rule never trips (coordinated omission). The limit shows as the throughput plateau and the end to end time.
  - **The main bottleneck is the server's thread pool, per event.**
    - FastAPI runs a sync generator with one `anyio.to_thread.run_sync` per event (`iterate_in_threadpool`), from anyio's default pool of 40 threads.
    - An answer is about 90 text events. Each one waits for a free thread, while many threads are held by requests blocked on S2 or on the quote pool.
    - So streaming slows (answer P50 3.9 → 22 s), while the first token, a few events in, does not.
  - **The second bottleneck is the quote pool (16 threads):** quotes P50 3.4 → 8.5 s.
  - The ceilings worked out on paper (`docs/capacity.md`: server threads 2.9-4.3, quote pool 2.8 per second) were close. The paper assumed one thread per request, but the real cost is one thread turn per event.
- **Limits:** the fakes are always fast and never refuse. The real APIs add their own limits on top: Anthropic input tokens at about 5.4 questions per second; Voyage's limit is unknown, above 2.56 per second.

### E34. Our own capacity after the async rewrite, paid APIs faked (2026-12-26, `ea77e29`)

- **Config:** as E33 (fakes, A3, same laptop, same stop rule), on the async request path:
  - `async def ask`;
  - AsyncAnthropic, httpx.AsyncClient for Voyage and for OpenSearch's REST API;
  - the A3 answers as asyncio tasks, so a cancel closes the stream at once.

  The steps were 24 → 32 → 48 → 64 → 96 → 128 → 160 users, 120 s each. One real question was checked first ($0.0095), to make sure the real async clients work.
- **Cost:** $0 (plus the one check).
- **Results (client side, seconds):**

  | users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 | total P99 | result |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | 24 | 284 | 2.37 | 0 | 4.7 | 7.7 | 9.6 | 15.0 | 20.6 | pass |
  | 32 | 399 | 3.33 | 0 | 4.5 | 7.6 | 9.3 | 15.7 | 18.0 | pass |
  | 48 | 567 | 4.72 | 0 | 4.6 | 7.3 | 9.2 | 16.6 | 19.2 | pass |
  | 64 | 793 | 6.61 | 0 | 4.6 | 7.7 | 9.1 | 15.3 | 18.6 | pass |
  | 96 | 1,171 | 9.76 | 0 | 4.6 | 7.6 | 9.0 | 15.7 | 19.1 | pass |
  | 128 | 1,554 | 12.95 | 0 | 4.7 | 7.8 | 9.3 | 15.7 | 19.2 | pass |
  | 160 | 1,960 | 16.33 | 0 | 4.7 | 7.7 | 9.3 | 15.9 | 19.1 | pass |

- **Against E33 (sync):**

  | users | sync per s | async per s | sync total P99 | async total P99 |
  |---:|---:|---:|---:|---:|
  | 48 | 3.12 | 4.72 | 24.5 s | 19.2 s |
  | 96 | 3.02 | 9.76 | 43.8 s | 19.1 s |

  The answer stage P50 at 96 users went from 22.2 s to 3.9 s.
- **Takeaway:**
  - **The thread limit is gone.** Throughput grows in step with users (about 9.8 s per question at every step), and no latency moved, up to 16.3 questions per second at 160 users. Our server's limit is above that, not yet found.
  - **The first sign of the next limit is OpenSearch**, in Docker on the same laptop as the server and locust. From 24 to 160 users, BM25 P95 went from 240 to 1,057 ms (P99 309 → 2,109 ms), and k-NN P95 from 215 to 487 ms. Retrieval P99 went from 3.1 to 4.3 s. The first token has not moved yet.
  - **With the real APIs, the limits are theirs:** Anthropic input tokens at about 5.4 questions per second, and the Voyage tier (unknown) for rerank.

### E35. Real Anthropic under load, with only the reranker faked (2026-12-26, `285fcad`, `QA_FAKE_APIS=rerank`)

- **Config:** the async app (E34) with real Anthropic and real Voyage embed. Only the reranker is a stand-in, which keeps the fused order after a recorded wait, so no Voyage rerank tokens are spent.
  - The steps were 32 → 48 → 64 users, 30 s each.
  - Same stop rule (ttft P99 ≤ 12 s, errors ≤ 1%), 300 dev questions.
- **Cost:** Anthropic $2.06 in the ledger ($1.92 in the request log for 486 finished questions, $0.0039 each; the gap is likely requests cut off when locust stopped, billed but never logged). That is above the $1.85 worst case quoted. Voyage rerank: 0 tokens. Anthropic total: $18.34 of $25.
- **Results (client side, seconds):**

  | users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 | total P99 | retries | result |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
  | 32 | 112 | 3.73 | 0 | 4.8 | 7.8 | 9.0 | 12.1 | 15.3 | - | pass |
  | 48 | 147 | 4.90 | 0 | 4.9 | 8.4 | 9.0 | 16.4 | 18.2 | - | pass |
  | 64 | 226 | 7.53 | 0 | 4.6 | 7.5 | 8.6 | 14.8 | 19.9 | - | pass |

- **Tokens:** 32.2K input and 2.0K output per question, in 2,239 calls (4.6 per question). The busiest minute used 8.67M input tokens against the 10M limit.
- **Takeaway:**
  - **The real APIs match the fakes.** At 48 users: 4.90 against 4.72 questions per second, with the same ttft P99 of 9.0-9.2 s. At 64 users the stages looked as they did at 32. So the real SDK's parsing and the real token events (E33-E34's open points 3 and 4) cost nothing visible up to 7.5 questions per second.
  - **7.53 per second is above the paper ceiling of about 5.4 (5.2 with this run's 32.2K input tokens per question),** but this is not a contradiction. The token limit is a bucket refilled continuously: a 30 s burst at 7.5 per second used about 7M tokens, which fits in the bucket. Sustained, 7.5 per second needs about 14.5M input tokens a minute and would be refused within a minute or two.
  - **The steps were too short to test a per-minute limit.** Doing that needs steps of 2 minutes or more, at about $1.9 a minute at this rate.
  - 0 retries and 0 errors.
