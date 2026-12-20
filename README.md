# Enterprise search with citations

Ask a question about a company's internal knowledge and get an answer whose sentences point to their sources. The focus is **citations you can trust**: we measure whether each cited document really supports its sentence, and we test the judge that does the measuring.

The company is simulated: [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) has 511,962 documents from nine tools (Slack, Gmail, Jira, Confluence and others) and 500 questions with reference answers.

**Status:** Phase 0 of 4. The baseline and the evaluation harness are done. Better search, enforced citations, the web app and latency tests come next; see `PLAN.md`.

## How it works today

```mermaid
flowchart LR
    D[511,962 documents] --> I[(OpenSearch<br/>BM25)]
    Q[Question] --> I
    I -->|top 5 whole documents| A[Claude Haiku 5.5]
    Q --> A
    A --> R[Answer with a citation<br/>per sentence]
    R --> J[LLM judge<br/>gpt-6-luna]
    G[Gold documents<br/>and answers] --> J
    G --> M[Retrieval metrics]
    I --> M
    H[30 hand labels +<br/>96 planted errors] -.checks.-> J
```

## Results

Baseline: BM25 top 5, whole documents, prompt-only citations. Choices are made on the 300 dev questions. The 200 test questions are run at the end of a phase and never used to tune.

| Search (full corpus) | Dev | Test |
| --- | ---: | ---: |
| Document recall@5 | 0.602 | 0.634 |
| Document recall@10 | 0.664 | 0.714 |

| Answers (judged by gpt-6-luna) | Dev | Test |
| --- | ---: | ---: |
| Correctness | 0.587 | 0.580 |
| Completeness | 0.564 | 0.570 |
| Faithfulness (reads low, the judge is strict here) | 0.894 | 0.889 |
| Citation precision | 0.981 | 0.961 |
| Citation recall | 0.773 | 0.776 |

| Latency, one machine | P50 | P95 | P99 |
| --- | ---: | ---: | ---: |
| BM25 search | 18 ms | 29 ms | 61 ms |
| Answer generation (300 dev questions) | 3.4 s | 7.8 s | - |

A second judge, GPT-5.4, scores the same test answers 0.575 on correctness and 0.591 on completeness, and agrees with gpt-6-luna on 191 of 200 answers.

BM25 document recall@10 over all 470 labelled questions is 68.4%, the same as the paper reports.

## What we learned so far

- **Search is the bottleneck.** With every needed document in the top 5, 97% of answers are right. With none, 2%. A bigger answering model would not help much.
- **An answer can be cited, faithful and wrong.** If search returns the wrong document, the answer can quote it perfectly. Citation metrics only mean something next to correctness.
- **98% agreement with a human hid a weak judge.** Nearly all labelled citations were right, so agreement could not show that the judge missed 37% of the wrong ones. Errors we planted on purpose did. After a prompt fix it caught 47 of 50 fresh ones.

More in `LEARNINGS.md`.

## Run it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, and API keys in `.env` (copy `.env.example`). Save the dataset's documents and questions as `documents.parquet` and `questions.parquet` in `data/raw/enterprise-rag-bench/` (source and licence in `DATA.md`).

```bash
uv sync
docker compose up -d
uv run python -m enterprise_qa.bm25 index
uv run python -m enterprise_qa.bm25 search
uv run python -m enterprise_qa.retrieval_metrics data/cache/retrieval/bm25-full.jsonl --split dev

# These two call paid APIs. --dry-run shows the cost first.
uv run python -m enterprise_qa.answering data/cache/retrieval/bm25-full.jsonl --dry-run
uv run python -m enterprise_qa.judge run ANSWERS.jsonl --model gpt-6-luna --dry-run

uv run pytest
```

Every stage caches its output, and a ledger stops any call that could pass the spending cap in `config.toml`.

## Where things are

| File | What it holds |
| --- | --- |
| `PLAN.md` | Phases and the next decision |
| `DECISIONS.md` | Each decision with its options, evidence and consequences |
| `EVALS.md` | Every evaluation run, with breakdowns and failures |
| `LEARNINGS.md` | Surprises, mistakes and trade-offs |
| `DATA.md`, `GLOSSARY.md` | The dataset, and the terms used here |
