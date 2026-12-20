# Resume bullets

Numbers come from `EVALS.md`. Updated at the end of each phase; last update: Phase 0.

- Built an evaluation harness for question answering with citations over 512K simulated enterprise documents (Slack, email, Jira, Confluence and five more sources), scoring retrieval, answer correctness, faithfulness and per-sentence citation support on a frozen 300/200 dev/test split.
- Reproduced a published BM25 baseline exactly (68.4% document recall@10), then traced answer errors to their stage: 97% of answers were correct when search found every needed document, 2% when it found none.
- Found that an LLM judge with 98% human agreement missed 37% of wrong citations, by testing it on 46 planted errors. Fixed the prompt and confirmed 94% detection on 50 unseen errors, at 1/26 of the cost of the strongest judge tested.
- Kept API spending under fixed caps with a pilot-based budget, cached calls and a ledger that blocks any call that could exceed the cap.
