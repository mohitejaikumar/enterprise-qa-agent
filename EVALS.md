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
