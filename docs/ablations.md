# Ablations: what each component buys

Every number here comes from per-question results already in `data/cache`, at $0: no model or judge was called. The tables are printed by

```
uv run python scripts/ablation_table.py            # cached; --refresh to score again
```

which reads the retrieval rankings (E1, E7, E12-E17, E30), reassembles every answer run's verdicts from the judge's call cache (`judge.assemble`, cache reads only), and reads the server's request log (E31, E32). Per-question scores are cached in `data/cache/metrics/ablation-*.json`.

**Rules.** Dev rows are the ones that chose components. Test rows are only the end-of-phase runs that were already made once (E6, E12, E16, E30), shown as totals; nothing here was chosen on them. All results are on the **50K-document subset** unless a row says "full corpus".

**Intervals.** 95% percentile bootstrap, 10,000 resamples of questions, seed 0. Every Δ is *paired*: both rows are scored on the same resampled questions. Pooled metrics (faithfulness, citation precision and recall) are resampled as a ratio of sums, the way the judge reports them. Missing answers count as wrong; abstentions add nothing to pooled metrics. Facts in 5,000 tokens uses `whole-extras` as the gold text on every row, so one yardstick runs down the ladder.

> **Paired bootstrap, in plain words.** Draw 300 dev questions with replacement, score both configurations on that same draw, and record the difference; repeat 10,000 times and take the middle 95% of the differences. Pairing matters because question difficulty is shared: `qst_0437` (count nine postmortems) is hard for every configuration, so it moves both rows together and cancels out of the difference. Example: dev recall@10 of fused search alone has an interval about 8 points wide (0.82-0.90), but fused minus BM25 is +0.060 with an interval of +0.024 to +0.098, clear of zero. Unpaired, the two rows' intervals overlap and you could not tell. The interval covers question sampling only. It does not cover the model giving a different answer on a rerun (see the rerun row in 2).

## Summary: what each component buys

- **Fusing BM25 with vectors** is the first real gain: +6.0 recall@10 on dev (+2.4 to +9.8), +5.4 on test. Vectors alone are no better than BM25 (−2.1, interval across zero); they help because they miss *different* questions.
- **The reranker is the biggest single step**: +7.0 recall@10 and +15.1 MRR on dev, +7.4 and +14.2 on test. Switching it off (a fallback to fused order) costs 7.6 points of recall@10 and 16.9 of MRR. Reranking the top 50 instead of 100 costs 1.9 points of recall@10 (−3.8 to −0.4).
- **Extra fields and the metadata header add almost nothing to recall** (0.0 and +0.7 points). The header adds ordering: +1.7 MRR on dev, mostly when the reranker also reads it.
- **Answers, E5 → E17:** correctness +22.3 points (+16.7 to +28.3) and completeness +19.8, with the same prompt and model. This step changed the corpus as well as the search, and section 3 estimates that **about two-thirds of it comes from the smaller corpus**.
- **Quotes (A+D) add no correctness by construction**, because the text does not change. They make the citation metrics stricter: precision falls from 0.977 to 0.906 on dev, because a citation without a word-for-word quote now fails.
- **The S2 candidates route (D29) costs no measurable correctness** on normal questions (dev −1.0, −2.7 to +0.7; test −1.5, −4.0 to +0.5). It halves confident wrong answers when the evidence is hidden: −4.6 points (−7.4 to −2.1) in r1 and −6.4 (−9.6 to −3.5) in r2.
- **A3 (S2 and the answers started together) cut time to first token** by 2.1 s at P50 and 3.4 s at P99, pooled over 1-12 users (both intervals clear of zero).

## 1. Retrieval, dev (282 questions with gold documents)

| Config | n | Recall@10 | Δ (95% paired) | MRR | Δ (95% paired) | Facts in 5,000 | Δ (95% paired) | Compared with | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25, `blocks-400` | 282 | 0.804 | – | 0.713 | – | 0.751 | – | – | E12 |
| Vectors alone (voyage-4-lite, HNSW fp16) | 282 | 0.783 | -0.021 (-0.069 to +0.026) | 0.690 | -0.023 (-0.073 to +0.028) | 0.765 | +0.014 (-0.029 to +0.057) | BM25 | E12 |
| BM25 + vectors, plain RRF (k=60) | 282 | 0.864 | +0.060 (+0.024 to +0.098) | 0.775 | +0.062 (+0.025 to +0.102) | 0.852 | +0.101 (+0.069 to +0.136) | BM25 | E12 |
| + rerank-3-lite on the fused top 100 | 282 | 0.934 | +0.070 (+0.039 to +0.104) | 0.927 | +0.151 (+0.115 to +0.189) | 0.904 | +0.052 (+0.031 to +0.075) | fused | E13 |
| + extra fields searched (`blocks-400-extras`) | 282 | 0.934 | +0.000 (+0.000 to +0.000) | 0.927 | +0.001 (+0.000 to +0.002) | 0.906 | +0.002 (-0.000 to +0.006) | + rerank | E14 |
| + metadata header in BM25 | 282 | 0.939 | +0.005 (-0.001 to +0.014) | 0.932 | +0.004 (+0.000 to +0.012) | 0.912 | +0.006 (+0.001 to +0.014) | + extras | E15 |
| + header in the reranker too (**final stack**) | 282 | 0.941 | +0.002 (-0.002 to +0.008) | 0.944 | +0.013 (+0.003 to +0.025) | 0.914 | +0.002 (+0.000 to +0.004) | + header in BM25 | E15 |
| Side: rerank the top 50 instead of 100 | 282 | 0.915 | -0.019 (-0.038 to -0.004) | 0.918 | -0.009 (-0.023 to +0.002) | 0.891 | -0.013 (-0.028 to -0.001) | + rerank | E13 |
| Side: final stack with the reranker off (fallback) | 282 | 0.865 | -0.076 (-0.109 to -0.044) | 0.775 | -0.169 (-0.207 to -0.132) | 0.857 | -0.057 (-0.081 to -0.036) | final | E15 |
| Side: final stack through `retrieve.py`, one at a time | 282 | 0.941 | +0.000 (+0.000 to +0.000) | 0.944 | -0.000 (-0.000 to +0.000) | 0.914 | +0.000 (-0.000 to +0.001) | final | E17 |
| **Total: final minus BM25** | 282 |  | +0.138 (+0.097 to +0.181) |  | +0.231 (+0.189 to +0.277) |  | +0.163 (+0.128 to +0.201) | BM25 | E12 → E15 |

Read the ladder top to bottom. Each "+" row adds one thing to the row named in "Compared with". Side rows change one thing in the row they name. "Vectors alone" and "fused" are both compared with BM25, because fusion adds the vectors to BM25.

- The served path (`retrieve.py`, one question at a time, as the app runs it) gives the same rankings as the batch evaluation: Δ 0.000.
- The header's gain is split here into its BM25 part (+0.004 MRR) and its reranker part (+0.013). E15 reported both against the base together (+0.017).
- The fallback row is what the final stack serves with the reranker off. The code has no automatic fallback today, so it is the quality an outage would leave if one were added.

## 1b. Retrieval, test (188 questions, end-of-phase runs only)

| Config | n | Recall@10 | Δ (95% paired) | MRR | Δ (95% paired) | Facts in 5,000 | Δ (95% paired) | Compared with | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25, `blocks-400` | 188 | 0.834 | – | 0.737 | – | 0.771 | – | – | E12 |
| Vectors alone (voyage-4-lite, HNSW fp16) | 188 | 0.802 | -0.032 (-0.093 to +0.027) | 0.710 | -0.026 (-0.085 to +0.030) | 0.762 | -0.009 (-0.065 to +0.044) | BM25 | E12 |
| BM25 + vectors, plain RRF (k=60) | 188 | 0.888 | +0.054 (+0.013 to +0.097) | 0.805 | +0.068 (+0.023 to +0.112) | 0.846 | +0.074 (+0.037 to +0.114) | BM25 | E12 |
| + extra fields + header in BM25, no rerank (= the fallback) | 188 | 0.881 | -0.007 (-0.027 to +0.011) | 0.812 | +0.007 (-0.012 to +0.027) | 0.842 | -0.004 (-0.018 to +0.008) | fused | E16 |
| + rerank-3-lite top 100, header in it (**final stack**) | 188 | 0.955 | +0.074 (+0.037 to +0.115) | 0.954 | +0.142 (+0.101 to +0.186) | 0.917 | +0.075 (+0.045 to +0.108) | fallback | E16 |
| Side: final stack through `retrieve.py`, one at a time | 188 | 0.956 | +0.001 (+0.000 to +0.003) | 0.955 | +0.000 (+0.000 to +0.001) | 0.921 | +0.004 (+0.000 to +0.013) | final | E30 |
| **Total: final minus BM25** | 188 |  | +0.121 (+0.075 to +0.170) |  | +0.218 (+0.169 to +0.269) |  | +0.145 (+0.104 to +0.189) | BM25 | E12 → E16 |

The intermediate dev steps (rerank without extras, extras alone) were never run on test, by design. The test ladder therefore has two steps after fusion: extra fields plus header in BM25 (no change, −0.7), then the reranker (+7.4).

## 2. Answers, dev (300 questions)

| Config | n | Correctness | Δ (95% paired) | Completeness | Δ (95% paired) | Faithfulness | Δ (95% paired) | Citation precision | Δ (95% paired) | Citation recall | Δ (95% paired) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 top 5 whole documents, full corpus (E5 prompt) | 300 | 0.587 | – | 0.564 | – | 0.894 | – | 0.981 | – | 0.773 | – | E5 |
| Phase 2 chunks, 5,000 tokens, 50K subset, same prompt and model | 300 | 0.810 | +0.223 (+0.167 to +0.283) | 0.761 | +0.198 (+0.151 to +0.244) | 0.910 | +0.016 (-0.004 to +0.037) | 0.977 | -0.004 (-0.015 to +0.008) | 0.812 | +0.039 (+0.016 to +0.062) | E17 |
| + quotes attached after the answer (A+D, D27) | 300 | 0.810 | +0.000 (same text) | 0.761 | +0.000 (same text) | 0.910 | +0.000 (+0.000 to +0.000) | 0.906 | -0.070 (-0.127 to -0.029) | 0.754 | -0.059 (-0.121 to -0.012) | E21 |
| + S2 check and candidates route (D29) | 300 | 0.800 | -0.010 (-0.027 to +0.007) | not judged |  | not judged |  | not judged |  | not judged |  | E28 |
| **Total: E17 + quotes minus E5** | 300 |  | +0.223 (+0.167 to +0.283) |  | +0.198 (+0.151 to +0.244) |  | +0.016 (-0.004 to +0.037) |  | -0.074 (-0.130 to -0.032) |  | -0.019 (-0.093 to +0.040) | E5 → E21 |

| Config | Refused, answerable | Δ rate (95% paired) | False refusals, chunk level | Unanswerable answered wrongly | Source |
| --- | --- | --- | --- | --- | --- |
| BM25 top 5 whole documents, full corpus (E5 prompt) | 49 / 288 | – | 1 | 0 / 12 | E5 |
| Phase 2 chunks, 5,000 tokens, 50K subset, same prompt and model | 9 / 288 | -13.9 pts (-18.4 to -9.4) | 3 | 0 / 12 | E17 |
| + quotes attached after the answer (A+D, D27) | 9 / 288 | +0.0 pts (+0.0 to +0.0) | 3 | 0 / 12 | E21 |
| + S2 check and candidates route (D29) | 9 / 288 | +0.0 pts (+0.0 to +0.0) | 3 | 0 / 12 | E28 |

Five runs of the unchanged E17 system (E25): correctness 0.810, 0.800, 0.817, 0.820, 0.783. Highest minus lowest (r4 − r5): +0.037 (+0.003 to +0.070).

"Not judged": the D29 run was judged only for correctness and refusals (`--metrics refusals`, E28). The 48 answers the route changed have no completeness, faithfulness or citation verdicts, so those columns cannot be filled without a paid judge run.

E17's own judgement file was overwritten by a later correctness-only run (E28). Its full metrics were rebuilt from the judge's call cache and match E17 exactly.

**Rerun noise.** The same system, run five times on the same contexts, scores 0.783 to 0.820 (E25). The paired interval between the highest and lowest run excludes zero (+3.7, +0.3 to +7.0), although nothing changed. Two things cause that: the bootstrap resamples questions but not the model's sampling, and picking the extreme pair of five is a selection. **So a single-run difference smaller than about 3-4 points is not evidence, whatever its interval says.** The E5 → E17 gain (+22.3) is far outside this. The D29 cost (−1.0) and every quote variant (−2 to −5) are inside it or near it.

## 2b. Answers, test (200 questions, end-of-phase runs only)

| Config | n | Correctness | Δ (95% paired) | Completeness | Δ (95% paired) | Faithfulness | Δ (95% paired) | Citation precision | Δ (95% paired) | Citation recall | Δ (95% paired) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 top 5 whole documents, full corpus | 200 | 0.580 | – | 0.570 | – | 0.889 | – | 0.961 | – | 0.776 | – | E6 |
| Phase 2 chunks, plain answer (no S2 route) | 200 | 0.830 | +0.250 (+0.175 to +0.320) | not judged |  | not judged |  | not judged |  | not judged |  | E30 |
| Final pipeline: chunks + S2 candidates + A+D quotes | 200 | 0.815 | -0.015 (-0.040 to +0.005) | 0.800 | – | 0.869 | – | 0.943 | – | 0.751 | – | E30 |
| **Total: final minus E6** | 200 |  | +0.235 (+0.165 to +0.305) |  | +0.230 (+0.174 to +0.286) |  | -0.020 (-0.056 to +0.013) |  | -0.018 (-0.042 to +0.004) |  | -0.025 (-0.066 to +0.018) | E6 → E30 |

| Config | Refused, answerable | Δ rate (95% paired) | False refusals, chunk level | Unanswerable answered wrongly | Source |
| --- | --- | --- | --- | --- | --- |
| BM25 top 5 whole documents, full corpus | 39 / 192 | – | n/a | 0 / 8 | E6 |
| Phase 2 chunks, plain answer (no S2 route) | 5 / 192 | -17.7 pts (-23.4 to -12.0) | 2 | 0 / 8 | E30 |
| Final pipeline: chunks + S2 candidates + A+D quotes | 6 / 192 | +0.5 pts (+0.0 to +1.6) | 2 | 0 / 8 | E30 |

The plain test answers were judged only for correctness and refusals (E30, to isolate D29), so the S2 and quote step on test can be read only on correctness. The headline 0.580 → 0.815 is the total row: +23.5 points (+16.5 to +30.5).

## 2c. Hidden evidence, dev (282 questions, gold documents removed from the ranking)

| Config | n | Wrong full answers | Δ (95% paired) | Refused | Source |
| --- | --- | --- | --- | --- | --- |
| Hidden evidence r1, E17 prompt | 282 | 26 (9.2%) | – | 121 | E26 |
| Hidden r1 + S2 candidates (D29) | 282 | 13 (4.6%) | -4.6 pts (-7.4 to -2.1) | 119 | E28 |
| Hidden r1 + V | 282 | 22 (7.8%) | -1.4 pts (-2.8 to -0.4) | 161 | E26 |
| Hidden r1 + S | 282 | 22 (7.8%) | -1.4 pts (-2.8 to -0.4) | 171 | E27 |
| Hidden r1 + S2 all four routes | 282 | 15 (5.3%) | -3.9 pts (-7.1 to -0.7) | 159 | E28 |
| Hidden, effort medium | 282 | 28 (9.9%) | +0.7 pts (-2.8 to +4.3) | 121 | E26 |
| Hidden evidence r2, E17 prompt (rerun: noise check) | 282 | 40 (14.2%) | +5.0 pts (+1.1 to +8.9) | 116 | E26 |
| Hidden r2 + S2 candidates (D29) | 282 | 22 (7.8%) | -6.4 pts (-9.6 to -3.5) | 117 | E28 |
| Hidden r2 + V | 282 | 34 (12.1%) | -2.1 pts (-3.9 to -0.7) | 167 | E26 |
| Hidden r2 + S | 282 | 35 (12.4%) | -1.8 pts (-3.5 to -0.4) | 164 | E27 |
| Hidden r2 + S2 all four routes | 282 | 19 (6.7%) | -7.4 pts (-11.3 to -3.9) | 158 | E28 |

r1 and r2 are the same system run twice. They differ by 5.0 points (+1.1 to +8.9), so each candidate is compared with *its own* baseline run, on the same contexts. The candidates route is the only check that cuts wrong full answers by about half in both runs without adding refusals on normal questions (E28). V and S cut them by 15% and double false refusals on normal questions (E26, E27).

## 2d. Alternatives tried against E17 (dev, same 300 questions)

| Variant vs E17 | Correctness | Δ (95% paired) | Completeness | Δ (95% paired) | Faithfulness | Citation recall | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E17 rerun 2, nothing changed | 0.800 | -0.010 (-0.040 to +0.020) | not judged |  | not judged | not judged | E25 |
| E17 rerun 3, nothing changed | 0.817 | +0.007 (-0.023 to +0.037) | not judged |  | not judged | not judged | E25 |
| E17 rerun 4, nothing changed | 0.820 | +0.010 (-0.020 to +0.040) | not judged |  | not judged | not judged | E25 |
| E17 rerun 5, nothing changed | 0.783 | -0.027 (-0.057 to +0.003) | not judged |  | not judged | not judged | E25 |
| B: quotes written with the answer | 0.757 | -0.053 (-0.087 to -0.020) | 0.680 | -0.081 (-0.107 to -0.055) | 0.922 | 0.926 | E18 |
| B2: quotes + completeness rule | 0.770 | -0.040 (-0.077 to -0.003) | 0.731 | -0.031 (-0.053 to -0.007) | 0.935 | 0.934 | E19 |
| B3: quotes + leave to infer | 0.790 | -0.020 (-0.050 to +0.010) | 0.730 | -0.031 (-0.052 to -0.010) | 0.910 | 0.926 | E20 |
| B2 at effort medium | 0.790 | -0.020 (-0.053 to +0.010) | 0.737 | -0.024 (-0.045 to -0.002) | 0.943 | 0.931 | E20 |
| C-drop: LLM verifier removes sentences | 0.763 | -0.047 (-0.077 to -0.020) | 0.730 | -0.031 (-0.050 to -0.013) | 0.913 | 0.860 | E18 |
| V: conditions verifier, hard veto | 0.790 | -0.020 (-0.037 to -0.007) | not judged |  | 0.914 | 0.816 | E26 |
| S: sufficiency check, hard veto | 0.790 | -0.020 (-0.037 to -0.007) | 0.754 | -0.008 (-0.016 to -0.002) | 0.914 | 0.816 | E27 |
| S2 with all four routes | 0.790 | -0.020 (-0.047 to +0.007) | not judged |  | not judged | not judged | E28 |
| M: answer at effort medium | 0.823 | +0.013 (-0.013 to +0.040) | not judged |  | not judged | not judged | E26 |
| + S2 check and candidates route (D29) | 0.800 | -0.010 (-0.027 to +0.007) | not judged |  | not judged | not judged | E28 |

Read this with the rerun rows at the top: anything within about ±3 points of E17 is within what a rerun moves. Quotes written with the answer (B, B2) and the verifier (C) lose correctness clearly beyond that. B3, B2-medium, V, S and S2-all lose 2 points, which is at the edge of noise. That is why D27 attaches quotes *after* the answer instead.

V's and S's faithfulness and citation recall are over the answers they kept. Those are E17's texts, so the figures say little about the vetoes.

## 2e. Citations and quotes in the answer text

| Answers | Sentences with a citation | Claims with a citation | Cited (sentence, chunk) pairs with a word-for-word quote |
| --- | --- | --- | --- |
| BM25 top 5 whole documents, full corpus (E5 prompt) (dev) | 1777 / 2252 (78.9%) | 1726 / 2010 (85.9%) | 0 / 1943 (0.0%) |
| Phase 2 chunks, 5,000 tokens, 50K subset, same prompt and model (dev) | 1869 / 2331 (80.2%) | 1832 / 2119 (86.5%) | 0 / 2287 (0.0%) |
| + quotes attached after the answer (A+D, D27) (dev) | 1869 / 2331 (80.2%) | 1832 / 2119 (86.5%) | 2084 / 2287 (91.1%) |
| BM25 top 5 whole documents, full corpus (test) | 1045 / 1296 (80.6%) | 1010 / 1163 (86.8%) | 0 / 1217 (0.0%) |
| Final pipeline: chunks + S2 candidates + A+D quotes (test) | 1214 / 1545 (78.6%) | 1188 / 1414 (84.0%) | 1481 / 1537 (96.4%) |

"Claims" are sentences the judge called supported or unsupported. Headings, lead-ins and "the documents do not say X" sentences are not claims. **One claim in six has no citation** (84.0% on test). The pipeline checks every quote word for word, and the app highlights only quotes that pass (`verified` in `pipeline.py`). On test, 1,837 of the 1,873 quotes shown pass (98.1%), and 96.4% of cited (sentence, chunk) pairs carry a passing quote.

## 3. Corpus confound

E5 searched the **full 512K-document corpus**. E17 searched the **50K subset**: every gold document plus distractors sampled in proportion. So the E5 → E17 correctness gain (+22.3 on dev) mixes two changes:
1. better search: chunks, vectors, fusion, reranking, a 5,000-token context;
2. fewer distractors.

**What the cache can isolate, at $0: retrieval.** E1 (BM25 over whole documents, full corpus) and E7's `whole` run (BM25 over whole documents, 50K subset) use the same analyzer, the same BM25 settings and title + text. They differ only in the corpus, on the same 282 dev questions. (One small difference: E7's text comes from the parsed documents, E1's from the raw content field.)

BM25 over whole documents (title + text, standard analyzer, default BM25), 282 dev questions with gold documents, top 50:

| Metric | Full corpus, 512K (E1) | 50K subset (E7) | Δ subset − full (95%) | Final stack, subset (E15) | Δ final − subset BM25 (95%) |
| --- | --- | --- | --- | --- | --- |
| Recall@5 | 0.602 | 0.762 | +0.160 (+0.122 to +0.199) | – | – |
| Recall@10 | 0.664 | 0.812 | +0.147 (+0.110 to +0.187) | 0.941 | +0.129 (+0.090 to +0.172) |
| MRR | 0.590 | 0.728 | +0.139 (+0.111 to +0.168) | 0.944 | +0.216 (+0.173 to +0.261) |

All gold documents in what the model reads: E5 context (full-corpus BM25 top 5) 154, subset BM25 top 5 203, E17 context (final stack, 5,000 tokens) 251 of 282.

E5 correctness by what its search found: all 0.974 (n=154), some 0.237 (n=38), none 0.022 (n=90). Bucket moves, full → subset: all->all 154, none->all 33, none->none 54, none->some 3, some->all 16, some->some 22.

| Answers, dev (n=300) | Correctness | Δ vs previous row (95% paired) |
| --- | --- | --- |
| E5, full corpus (measured) | 0.587 | – |
| E5 on the subset (projected, not measured) | 0.735 | +0.148 (+0.110 to +0.189) |
| E17, final chunks on the subset (measured) | 0.810 | +0.075 (+0.021 to +0.130) |
| Total E5 → E17 |  | +0.223 (+0.167 to +0.283) |

**What this shows.**
- **Measured:** the smaller corpus alone raises BM25 recall@10 by 14.7 points (+11.0 to +18.7). The search stack then adds 12.9 points (+9.0 to +17.2) on the subset. So **about half of the retrieval gain from E5's search to the final stack is the corpus**, not the stack.
- **Projected, not measured:** E5's correctness depends almost entirely on what its search found: 97% when every gold document is in the top 5, 24% when some are, 2% when none are. If E5's system had searched the subset, 52 questions would move into a better bucket (49 of them to "all gold found"). Giving each of them its bucket's E5 rate predicts 0.735 correctness. On this estimate, the corpus explains +14.8 of the +22.3 points (two-thirds), and chunks plus the search stack explain +7.5 (+2.1 to +13.0).
- **Assumptions of the projection.** Correctness depends only on whether the gold documents are in the context. Fewer near duplicates in a context that already holds the gold would not help, which probably makes the corpus share an underestimate. The bucket rates are fixed at their E5 values, so the interval covers question sampling only. It is an estimate for planning, not a result.

**What can be attributed, and what cannot.**

| Claim | Status |
| --- | --- |
| "The final stack beats BM25 by 12-14 points of recall@10 on the subset" | Supported (dev and test ladders; same corpus on both rows) |
| "Fusion and the reranker are where the recall comes from" | Supported (dev ladder; test agrees) |
| "Correctness rose from 0.58 to 0.82" | Supported as a total (test, n=200, one run) |
| "Correctness rose *because of* better retrieval / chunks" | **Not supported alone.** Corpus and stack changed together; the $0 analysis attributes about a third to the stack |
| "The full-corpus system would score 0.82" | **Not supported.** Nothing was run on the full corpus after Phase 0 (D26) |
| "Quotes / S2 improve correctness" | **Not supported, and not claimed.** They add none (−1.0 to 0.0); their value is citations shown and fewer wrong answers on hidden evidence |

**How to measure it instead of projecting it** (needs your approval, CLAUDE.md spend rule): answer the 300 dev questions with E5's exact configuration, BM25 top 5 whole documents, but from the cached subset ranking (`retrieval/chunks/whole-bm25.jsonl`). Then judge them. At E5's logged cost that is about $0.52 Anthropic + $0.59 OpenAI. It turns the projected row into a measured one with a real paired interval. The other direction (the final stack on the full corpus) is D26's deferred full-corpus run.

## 4. Latency

**From the server's request log** (E31 before A3, E32 after; same laptop, same steps, same 300 dev questions; real APIs). These are server-side times, slightly below locust's client-side numbers in EVALS. The requests differ between runs, so the intervals are unpaired: each run is resampled on its own.

| Users (server log) | n before / after A3 | ttft P50 before → after | Δ P50 (95%) | ttft P99 before → after | Δ P99 (95%) |
| --- | --- | --- | --- | --- | --- |
| 1 | 11 / 14 | 7.9 → 5.7 s | -2.1 s (-3.9 to +0.1) | 10.3 → 7.9 s | -2.4 s (-3.5 to -0.7) |
| 2 | 21 / 28 | 7.7 → 5.2 s | -2.5 s (-3.2 to -0.5) | 11.8 → 9.3 s | -2.5 s (-5.4 to +0.4) |
| 4 | 51 / 68 | 6.2 → 4.4 s | -1.8 s (-2.2 to -1.1) | 11.3 → 7.8 s | -3.5 s (-4.2 to -1.0) |
| 8 | 88 / 107 | 7.1 → 5.0 s | -2.1 s (-3.1 to -1.4) | 11.8 → 8.7 s | -3.1 s (-4.6 to -2.2) |
| 12 | 104 / 162 | 6.7 → 4.4 s | -2.4 s (-3.0 to -1.6) | 13.2 → 9.6 s | -3.6 s (-5.4 to -1.9) |
| 1-12 pooled | 275 / 379 | 6.6 → 4.6 s | -2.1 s (-2.6 to -1.6) | 12.4 → 9.0 s | -3.4 s (-4.8 to -2.1) |

**From logged numbers** (no per-request data needed):

One question at a time (no load), stage times:

| Run | Pipeline | n | Retrieval P50 / P99 | S2 P50 / P99 | Answer P50 / P95 | Quotes P50 / P95 | Source |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| Dev | Phase 2 stack + plain answer | 300 | 1.1 / 2.8 s | – | 2.7 / 7.2 s | – | E17 |
| Test | + S2 before the answer, quotes after | 200 | 1.4 / 3.7 s | 2.7 / 6.4 s | 2.6 / 6.9 s | 1.9 / 13.8 s | E30 |

Under load (locust, client side, closed loop):

| Users | Change | Finished n | ttft P50 | ttft P99 | Total P99 | Questions/s | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12 | serial S2 → answer (before A3) | 114 | 6.8 s | 14.0 s | 23.7 s | 0.95 | E31 |
| 12 | **A3:** S2 and both answers start together | 158 | 4.4 s | 9.9 s | 20.5 s | 1.32 | E32 |
| 24 | A3 | 307 | 4.5 s | 9.5 s | 24.4 s | 2.56 | E32 |
| 96 | A3, paid APIs faked, sync server | 363 | 5.2 s | 10.2 s | 43.8 s | 3.02 | E33 |
| 96 | **async request path**, APIs faked | 1,171 | 4.6 s | 9.0 s | 19.1 s | 9.76 | E34 |

- **A3 changed time to first token.** The first token no longer waits for S2 and then the answer one after the other. It costs +29% per question ($0.0033 → $0.0042, E32), because the answer that is not used is cancelled after it has started.
- **Async changed throughput and the end-to-end tail under load, not the first token.** With the APIs faked, ttft P99 stayed at about 9-10 s while throughput tripled at 96 users. The E34 number measures our server, because the slow calls are stand-ins. It is not a capacity claim for the real APIs.
- **Where the remaining ~9-10 s P99 goes:** nothing is shown until S2 decides, so the first token waits for retrieval (P99 3.7 s in E30; the reranker is 95% of search time, E16) plus S2 (P99 6.4 s). Their sum, about 10 s, matches the observed P99. Getting under ~4 s means streaming before S2 decides, which gives up D29's protection on near matches, or a faster S2 and reranker. That is a decision gate, not a tweak.
- **P99 over 100-160 requests is the slowest one or two requests.** The pooled 1-12-user row (275 / 379 requests) is the more reliable estimate of the cut: −3.4 s (−4.8 to −2.1) at P99 and −2.1 s (−2.6 to −1.6) at P50.

## 5. What the cache could not answer

- **No measured corpus isolation for answers.** No answer run used BM25 on the subset, or the final stack on the full corpus. Section 3 projects it; the $1.1 run above would measure it.
- **No subset BM25 over whole documents for test** (only dev, E7), so the confound analysis is dev only.
- **No answers with the reranker off, or with fusion only.** The split of the answer gain between fusion and reranking is known only through retrieval proxies (recall, facts in 5,000).
- **Context budget for answers:** answers at 2,000 and 8,000 tokens were generated (E17) but never judged.
- **D29 on dev, and the plain test answers,** have only correctness and refusal verdicts. Completeness and citation metrics for the routed answers would need a judge run.
- **The whole final dev pipeline** (E17 + D29 + quotes) was never judged as one run on dev. Its parts were.
- **Reruns (E25)** have correctness only.
- **Latency:** locust kept only aggregates, so per-request client-side times are not cached. The server log was used for the intervals.

## 6. Resume claims against the ablation

| RESUME.md bullet | Supporting rows | Verdict | Suggested wording |
| --- | --- | --- | --- |
| 1. Recall@10 0.83 → 0.96 (n=188) with hybrid BM25/vector search and reranking | 1b total +0.121 (+0.075 to +0.170); fusion +0.054, reranker +0.074 on test; same on dev (1) | **Supported.** Extra fields and the header add ~0 to recall, so "hybrid search and reranking" names the right parts | Keep. Optional: "most of it from fusion (+5 pts) and reranking (+7 pts)" |
| 2. Correctness 0.58 → 0.82 (n=200), "by feeding the model reranked chunks instead of BM25 documents, with the same prompt and model" | 2b total +0.235 (+0.165 to +0.305); 3: corpus alone +14.7 recall@10, projected two-thirds of the dev correctness gain | **Total supported; the "by" is not.** The corpus changed at the same time | "Raised held-out correctness from 0.58 to 0.82 (n=200, same prompt and model) by moving from BM25 over whole documents to reranked chunks on a 50K subset; a corpus ablation credits about a third of the gain to search and the rest to the smaller corpus." |
| 2 (cont.). "Every sentence cites a source, and each quote is verified word for word (0.94 precision)" | 2e: 78.6% of sentences and 84.0% of claims have a citation on test; 98.1% of quotes pass; citation precision 0.943 (E30) | **"Every sentence" is false**; the quote check and 0.94 are right | "Answers cite their sources (84% of claims), and every quote is checked word for word before it is highlighted (0.94 citation precision)." |
| 3. Judge: 50 planted errors, 94% caught (up from 63%), 30 hand-labelled answers, 1/26 cost | Not an ablation; E3/E4 logged: 47/50 (84-98%) on a fresh set; 63% was 29/46 on the earlier set | **Supported, with a caveat:** the 63% and the 94% are on different sets (on the first set the new prompt scored 91%, but that set was used to write it) | "…94% of 50 fresh planted errors caught (63% before a prompt fix)…" is accurate as written; say "on a fresh set" if asked |
| 4. P99 ttft −29% (14.0 → 9.9 s at 12 users) by running the sufficiency check and both drafts in parallel, $0.0042/question | 4: server log at 12 users −3.6 s (−5.4 to −1.9), n=104/162; pooled 1-12 users −3.4 s (−4.8 to −2.1); P50 −2.1 s | **Supported**, A3 being the only change between E31 and E32. The runs were on different days, so API speed can differ; the intervals are unpaired | Keep. A stronger and less noisy version: "cut median time to first token from 6.8 to 4.4 s and P99 by 29%". Mention the +29% cost if asked |

## 7. Numbers that differ from EVALS.md

| What | Here | EVALS.md | Why |
| --- | --- | --- | --- |
| E18 B correctness / Δ vs E17 | 0.757, −0.053 (−0.087 to −0.020) | 0.759, −0.050 (−0.084 to −0.020) (E18) | One answer ran out of tokens. E18 left it out (299); here it counts as wrong, as E20 and E26 do. Completeness 0.680 against 0.683 for the same reason |
| Facts in 5,000, dev fused / reranked top 100 | 0.852 / 0.904 | 0.853 / 0.905 (E12, E13) | Gold text `whole-extras` here, `whole` there (E14 noted ≤0.001) |
| Facts in 5,000, test BM25 | 0.771 | 0.772 (E12) | Same yardstick difference |
| ttft P99 at 12 users, before → after A3 | 13.2 → 9.6 s (server log) | 14.0 → 9.9 s (E31, E32) | Server-side against locust's client side. Both are about −27% to −29% |
| Served test path, facts in 5,000 | 0.921 against 0.917 for the batch run | E30: top-10 overlap 0.993 | `retrieve.py` re-embedded the test questions one at a time; rankings differ slightly |
| Interval endpoints in general | e.g. fused − BM25 dev recall@10 upper +0.098 | +0.096 (E12) | 10,000 resamples here, 2,000 there |

Every mean on the ladders matches EVALS.md, apart from the rows above: E5, E6, E12-E17, E21, E25-E28, E30 and the hidden-evidence counts 26 / 40 / 13 / 22.

## 8. Interview questions on these ablations

1. **Why paired intervals, not each row's own interval?** Questions differ far more in difficulty than configurations do. Pairing cancels the shared difficulty, so a 6-point gain that is invisible in overlapping per-row intervals (0.76-0.85 against 0.82-0.90) becomes +2.4 to +9.8, clear of zero.
2. **Your test correctness went from 0.58 to 0.82. How much of that is your retrieval work?** Less than the headline suggests. The baseline searched 512K documents and the new system 50K. On the same questions, the smaller corpus alone lifts BM25 recall@10 by 15 points. A bucket projection attributes about two-thirds of the dev correctness gain to the corpus. The measured split would cost about $1 and is the next run.
3. **The paired interval between two reruns of the same system excludes zero. Is your bootstrap broken?** No. It resamples questions, not the model's sampling, and the highest-minus-lowest of five runs is a selected comparison. That is why we treat anything under about 3-4 points as noise and use a frozen pass^5 suite (E25) for regressions.
4. **The extra fields and the metadata header add ~0 recall. Why keep them?** They were chosen on dev for small, consistent gains in what the model reads and in ordering: header MRR +1.7 (+0.5 to +3.1), facts +0.8 (+0.2 to +1.6). They cost no new vectors. On test, the extras-plus-header step was −0.7 recall (interval across zero), so the claim is "no harm, small ordering gain", not "better recall".
5. **Quotes and S2 lower or keep correctness. How do you justify the cost?** They target other metrics. Quotes give exact, checkable snippets (98% pass the word-for-word check) at the price of a stricter precision metric. S2's candidates route halves confident wrong answers when the evidence is missing (−4.6 and −6.4 points in two runs). It does that within noise on normal questions, and the extra latency is hidden by A3. An ablation shows what a component buys, and these buy safety, not correctness.
