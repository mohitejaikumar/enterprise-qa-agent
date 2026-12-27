# Resume bullets

**Enterprise Search with Citations** · Python, FastAPI, OpenSearch, Claude Haiku 5.5, Voyage AI

Data: [EnterpriseRAG-Bench](https://arxiv.org/abs/2605.05253) (Onyx, 2026, MIT). It is a public benchmark of one synthetic company's internal knowledge: 512K documents from nine tools (Slack, Gmail, Jira, Linear, Confluence, GitHub and others), plus 500 questions with gold answers and gold documents. Retrieval and answer results are on the **full corpus**, on held-out test questions; the permissions bullet is on the full corpus too (2.1M chunks), on dev questions.

- Built a cited question-answering system over 512K documents from nine workplace tools (EnterpriseRAG-Bench: Slack, Gmail, Jira, Confluence and others), raising held-out recall@10 from 0.71 to 0.87 and MRR from 0.61 to 0.86 (n=188) with LLM query rewriting, hybrid BM25/vector search over 2.1M chunks and reranking.
- Raised held-out answer correctness from 0.58 to 0.71 (n=200; paired 95% CI +5.5 to +19 points; same prompt and model) by answering from reranked chunks instead of BM25 documents; 81% of claims carry a citation, and every quote is checked word for word before it is highlighted (0.93 citation precision).
- Validated the LLM judge at 1/26 the cost of a larger one: it matched my hand labels on 27 of 30 answers for correctness (κ 0.80), with no false passes, and caught 94% of 50 unseen planted citation errors (63% on an earlier set before a prompt fix).
- Cut P99 time to first token by 29% (14.0 s to 9.9 s at 12 concurrent users), by running the sufficiency check and both answer drafts in parallel, at $0.0042 per question.
- Added per-user permissions to retrieval: an ACL per document, derived from channel, mailbox, project and drive membership (97K users, 50 groups), filters both searches before ranking, so neither the reranker nor the LLM ever reads a forbidden chunk. 0 leaks in 846 user-question pairs and 390 adversarial queries on a 2.1M-chunk index, with filtered vector recall 0.98-1.00 of exact search; filtering after the search instead left narrow-access users with no results in 67% of cases.

## Number sources

| # | Number | Source | Set |
| --- | --- | --- | --- |
| data | 511,962 documents from nine tools, 500 questions; 2,131,547 chunks; 300 dev / 200 test | `DATA.md`; `EVALS.md` E37, E42 | – |
| 1 | Recall@10 0.714 → 0.874 (+16.1 points, paired 95% interval +10.5 to +22.0); MRR 0.614 → 0.864 (+25.1) | `EVALS.md` E1 (BM25, whole documents), E42 (final stack, D34); `README.md` "The full corpus" | test, the 188 test questions that have gold documents, full corpus |
| 1 | Stack: Claude Haiku query rewriting (2-3 extra queries), voyage-4-lite, OpenSearch HNSW fp16, RRF k=60, rerank-3-lite on the fused top 300; the base chosen on dev on a 50K subset, rewriting and depth 300 chosen on dev on the full corpus (E38-E41) | `DECISIONS.md` D21-D23, D25, D26, D34 | chosen on dev |
| 2 | Correctness 0.580 → 0.705 (paired +0.125, +0.055 to +0.190) | `EVALS.md` E6 (baseline), E42 (final) | test, n=200, full corpus |
| 2 | Why "by": same corpus, prompt and model; only the retrieved context changed, and quotes and the S2 route add no correctness on dev (D27, E28) | `EVALS.md` E28, E42; `docs/ablations.md` | dev, test |
| 2 | Citation precision 0.929, strict: the quote must be word for word in the cited chunk | `EVALS.md` E42; `DECISIONS.md` D27 | test, full corpus |
| 2 | 80.5% of claims (1,279/1,588) have a citation; 94.4% of cited sentence-chunk pairs have a word-for-word quote; the app highlights only those | `EVALS.md` E42 | test, full corpus |
| 3 | 47/50 planted errors caught (84-98%) on a fresh set written after the prompt fix; 29/46 on the first set before it; 50/51 hand-labelled citations agree (most labels were "supported", so this alone says little) | `EVALS.md` E2, E3, E4 | calibration sets from dev answers; an LLM planted the errors |
| 3 | Correctness agrees with my labels on 27/30 (95% interval 0.74-0.97), κ 0.80; 0 false passes of 12 answers I rejected (upper 95% bound about 26%), all 3 disagreements are the judge rejecting answers I accepted; labels are on Phase 0 baseline answers only | `EVALS.md` E2; `calibration/labels.md` | 30 dev answers, BM25 baseline |
| 3 | 1/26 cost: gpt-6-luna $0.34 vs gpt-5.4 $8.97 per 300 answers | `DECISIONS.md` D17 | – |
| 4 | TTFT P99 14.0 s → 9.9 s at 12 users | `EVALS.md` E31 → E32; `DECISIONS.md` D30 | load test, real APIs, 50K-subset index, stack before D34 (no rewriting, rerank top 100); not re-measured with D34 |
| 4 | $0.0042 per question | `EVALS.md` E32 | load test, real APIs |
| 5 | ACL per document from source metadata: 50,000 documents, 17,990 open to everyone, 22,129 users, 49 groups; synthetic, because the benchmark ships no permissions | `EVALS.md` E36; `docs/permissions.md`; `DECISIONS.md` D33 | 50K subset |
| 5 | 0 leaks: 846 (question, user) pairs (asker, colleague, one-group guest per question) and 294 attacks; every returned chunk checked against the ACL file directly. An outsider asking with a private chunk's own text and vector: found 0 of 200 times filtered, first 200 of 200 unfiltered | `EVALS.md` E36, E48 | dev, 282 questions, 50K subset |
| 5 | Post-filtering (unfiltered top 300, forbidden chunks dropped): a one-group guest got 0 chunks in 60.3% of pairs; pre-filtering returned every chunk the guest could match | `EVALS.md` E36 | dev, 50K subset |
| 5 | ACL per document on the full corpus: 511,958 documents, 184,056 open to everyone, 97,403 users, 50 groups; 2,131,547 chunks, each carrying its document's ACL in the vector index | `EVALS.md` E49; `docs/permissions.md` 4c | full corpus |
| 5 | 0 leaks: 846 (question, user) pairs and 390 attacks; an outsider found the target 0 of 300 times filtered, first 296 of 300 unfiltered. Filtered vector recall@300 against exact search 0.989 / 0.978 / 0.999 (asker / colleague / guest) | `EVALS.md` E49 | dev, 282 questions, full corpus |
| 5 | Post-filtering: a one-group guest got 0 chunks in 67.0% of pairs | `EVALS.md` E49 | dev, full corpus |
| 5 | Not in the bullet: filtered k-NN 330 ms P50 / 3.4 s P99 against 59 ms unfiltered (full corpus, E49). Subset: filtered vector recall@300 against exact search 0.972 / 0.948 / 1.000 (asker / colleague / guest) at ef_search 1600 with exact search below 20,000 permitted chunks, from 0.864 / 0.837 / 0.993 at ef 400; filtered k-NN +70 ms at P50 (id-list filter), the BM25 field filter free | `EVALS.md` E48 | dev, 50K subset |

The benchmark data is synthetic: language models wrote the documents.
