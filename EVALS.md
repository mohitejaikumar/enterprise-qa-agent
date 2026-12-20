# Eval log

## Current best (dev split, full corpus)

| Stage | Config | Document recall@5 | Document recall@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| Retrieval | BM25 | 0.602 | 0.664 | 0.590 |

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
