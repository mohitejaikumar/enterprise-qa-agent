# Resume bullets

Numbers come from `EVALS.md`. Updated at the end of each phase; last update: Phase 2.

- Built an evaluation harness for question answering with citations over 512K simulated enterprise documents (Slack, email, Jira, Confluence and five more sources), scoring retrieval, answer correctness, faithfulness and per-sentence citation support on a frozen 300/200 dev/test split.
- Reproduced a published BM25 baseline exactly (68.4% document recall@10), then traced answer errors to their stage: 97% of answers were correct when search found every needed document, 2% when it found none.
- Found that an LLM judge with 98% human agreement missed 37% of wrong citations, by testing it on 46 planted errors. Fixed the prompt and confirmed 94% detection on 50 unseen errors, at 1/26 of the cost of the strongest judge tested.
- Kept API spending under fixed caps with a pilot-based budget, cached calls and a ledger that blocks any call that could exceed the cap.
- Raised document recall@10 on held-out test questions from 0.834 (BM25) to 0.955 and MRR from 0.737 to 0.954 on a 50K-document subset, with BM25 over a metadata header fused with voyage-4-lite vectors in OpenSearch HNSW and a Voyage reranker on the top 100 (P99 2.2 s). Each piece was chosen on the dev set against 6 chunking strategies, 5 embedding models, 2 vector stores and 4 rerankers; tuned fusion weights were rejected after 5-fold cross-validation showed they fitted noise.
- Measured approximate search against exact search instead of assuming it: found HNSW dropping gold chunks that exact search ranked first, fixed it (99.5% top-10 overlap at P95 under 10 ms), and halved index memory with 16-bit vectors at no measured quality loss.
