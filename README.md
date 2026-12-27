# Enterprise search with citations

Ask a question about a company's internal knowledge and get an answer whose sentences point to their sources. The focus is **citations you can trust**: we measure whether each cited document really supports its sentence, and we test the judge that does the measuring.

The company is simulated: [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) has 511,962 documents from nine tools (Slack, Gmail, Jira, Confluence and others) and 500 questions with reference answers.

**Status:** complete. The evaluation harness, ingestion, the retrieval stack (hybrid search, metadata, a reranker), answers with enforced citations, a streaming web app and load tests are built and measured on a 50K-document subset, on one laptop. The chosen stack was then re-run on all 511,962 documents (E37, below), and two retrieval changes chosen on that corpus's dev questions, query rewriting and a deeper rerank, were added (D34, E42); the app still serves the subset. It is intentionally not deployed: the aim was to build it correctly and learn from measuring it (D32).

## How it works today

```mermaid
flowchart LR
    Q[Question] --> W[Claude Haiku 5.5<br/>2-3 extra queries]
    Q --> S[BM25 + k-NN top 300<br/>per query, OpenSearch]
    W --> S
    S -->|RRF| F[Fused top 300]
    F --> RR[rerank-3-lite<br/>against the question]
    RR -->|best chunks,<br/>5,000 tokens| C[Context blocks]
    C --> S2{S2 check<br/>Claude Haiku}
    S2 -->|candidates| AC[Answer listing<br/>the candidates]
    S2 -->|any other verdict| AP[Plain answer,<br/>a citation per sentence]
    AC --> QT[Word-for-word quote<br/>per citation]
    AP --> QT
    QT --> J[LLM judge<br/>gpt-6-luna]
    G[Gold documents<br/>and answers] --> J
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

### Phase 1: search on the 50K-document subset

Chunks of whole messages and sections up to 400 tokens (D20), voyage-4-lite vectors (D21) in OpenSearch HNSW, fp16 (D22), fused with BM25 by reciprocal rank. The subset is easier than the full corpus, so compare rows with each other, not with the table above.

| Search, 50K subset | Recall@10 dev | Recall@10 test | MRR test | Answer words in 5,000 tokens, test | P95 test |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.804 | 0.834 | 0.737 | 0.772 | 36 ms |
| voyage-4-lite alone | 0.783 | 0.802 | 0.710 | 0.762 | 18 ms |
| Fused | 0.864 | 0.888 | 0.805 | 0.846 | 51 ms |

Latency is the two server searches from the laptop, without the ~350 ms call that embeds the question (E12).

### Phase 2: hybrid search, metadata and a reranker

```mermaid
flowchart LR
    Q[Question] --> B[(BM25 over<br/>metadata header + chunk)]
    Q --> E[voyage-4-lite] --> V[(HNSW k-NN<br/>fp16)]
    B -->|top 300| F[Reciprocal rank fusion]
    V -->|top 300| F
    F -->|top 100| R[Voyage rerank-3-lite<br/>reads header + chunk]
    R --> T[Top chunks<br/>for the answer]
```

| Search, 50K subset | Recall@10 dev | Recall@10 test | MRR test | Answer words in 5,000 tokens, test | P50 / P99 test |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (Phase 1) | 0.804 | 0.834 | 0.737 | 0.772 | 29 / 38 ms |
| Fused (Phase 1) | 0.864 | 0.888 | 0.805 | 0.846 | 44 / 55 ms |
| **Fused, then rerank-3-lite on the top 100, with extra fields and a metadata header** (D23-D25) | **0.941** | **0.955** | **0.954** | **0.917** | **689 ms / 2.2 s** |

On test, the final stack beats BM25 by 12 points of recall@10 (+7.5 to +17.0) and 22 points of MRR. The reranker gives most of it, chiefly on reworded questions (semantic recall@10 0.70 to 0.92), and takes 95% of the search time. Latency excludes the ~350 ms question embedding; the test answer-word column of the last row counts the extra fields in the reference text (E16). Tuning the fusion weights lost on held-out folds, so plain RRF stays (E13). Choices and what lost: `DECISIONS.md` D19-D26, `EVALS.md` E7-E16. These are subset numbers. On the full 512K-document corpus the same stack scores 0.835 recall@10 on test, against BM25's 0.714 there (E37, below).

### Phase 3: answers with enforced citations

```mermaid
flowchart LR
    Q[Question] --> S[Phase 2 search<br/>best chunks up to 5,000 tokens]
    S --> C{S2: can these blocks<br/>answer it? Haiku 5.5}
    C -->|several different things fit| L[Answer lists the candidates<br/>with their citations]
    C -->|otherwise| A[Plain answer, a citation<br/>per sentence, or 'not in context']
    L --> D[Second call: a word-for-word<br/>quote per citation]
    A --> D
    D --> U[Answer + clickable snippets]
```

| Answers (judged by gpt-6-luna) | Phase 0, test | Dev | **Test** |
| --- | ---: | ---: | ---: |
| Correctness | 0.580 | 0.800 | **0.815** (0.755-0.865) |
| Completeness | 0.570 | 0.761 | **0.800** |
| Faithfulness | 0.889 | 0.910 | **0.869** |
| Citation precision (a quote must be word for word) | 0.961 | 0.906 | **0.943** |
| Citation recall | 0.776 | 0.754 | **0.751** |
| False refusals (the answer was in the chunks shown) | – | 3 / 288 | **2 / 192** |
| Unanswerable questions answered wrongly | – | 0 / 12 | **0 / 8** |

| Context shown to the model, test | By document | **By chunk** |
| --- | ---: | ---: |
| Recall (gold document / every answer fact shown) | 0.957 | **0.811** |
| Precision@5 | 0.528 | **0.418** |

| Latency, test, one question at a time | P50 | P95 | P99 |
| --- | ---: | ---: | ---: |
| Search (embed, BM25, k-NN, rerank) | 1.4 s | 3.0 s | 3.7 s |
| Sufficiency check S2 (before the answer) | 2.7 s | 5.6 s | 6.4 s |
| Answer | 2.6 s | 6.9 s | 7.9 s |
| Quotes (after the answer is shown) | 1.9 s | 13.8 s | – |

**Hard case: the right document is missing.** We hid the gold documents of all 282 answerable dev questions. The plain answer then gave a confident wrong answer about a look-alike customer or incident 9-14% of the time. Two checks (a verifier after the answer, and a sufficiency judge before it) cut that by only 15% and doubled false refusals. Routing on the pre-answer check's "several things fit" verdict, so the answer lists the candidates instead of picking one, halved it to 4.6-7.8%. False refusals stayed the same and correctness moved −1 point (E26-E28, D29). On normal test questions, where look-alikes are rare, the route had no measurable effect either way (E30).

Prompt-only citations were already 97.7% precise on dev. A second call that finds the exact quote after the answer keeps the answer text unchanged and gives the app snippets for 90% of cited sentences (D27). Faithfulness fell 4 points on test, on questions the route did not touch too. Choices and what lost: `DECISIONS.md` D27-D29, `EVALS.md` E17-E30.

### The full corpus: all 511,962 documents

The chosen stack, unchanged, on every document: 2,131,547 chunks, a 4.5 GB HNSW graph, about 590M tokens embedded for $9.66 (E37). Both rows of each pair search the same corpus, so the gain is the search stack alone. Test split; the subset rows are for scale.

| Test | Corpus | Recall@10 | MRR | Correctness | Citation precision | Retrieval P99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Phase 0: BM25 top 5 documents (E1, E6) | full | 0.714 | 0.614 | 0.580 | 0.961 | – |
| Chosen stack and answer pipeline (E37) | full | 0.835 | 0.827 | 0.665 | 0.924 | 4.1 s |
| **+ query rewriting, rerank top 300 (D34, E42)** | full | **0.874** | **0.864** | **0.705** | 0.929 | 9.9 s |
| Same, 50K subset (E16, E30) | subset | 0.956 | 0.955 | 0.815 | 0.943 | 3.7 s |

- **The stack's own gain, measured:** recall@10 +0.121 (+0.069 to +0.176) and correctness +0.085 (+0.020 to +0.150), paired on the same questions. On the subset, part of the correctness gain had come from fewer distractors; the projection made before this run (+0.075 from the search) was close.
- **What the full corpus costs:** 12 points of recall@10 and 15 of correctness against the subset. The loss is on reworded (semantic recall@10 0.92 → 0.62) and project questions, where another document on the same topic now ranks first. Retrieval P99 grows by 0.35 s, mostly in the vector search.
- **Fixing it on the full corpus (D34):** most lost gold documents never reached the reranker (E37: 23 of 287 on test outside the fused top 300). Claude Haiku now writes two or three extra search queries in a document's own words, every query is searched and fused, and the reranker reads the fused top 300 instead of 100. Chosen on dev (recall@10 +0.065, correctness +0.064, E40-E41), then run once on test: recall@10 +0.039 (+0.016 to +0.069) and correctness +0.040 (−0.005 to +0.090) over E37; +0.125 (+0.055 to +0.190) correctness over Phase 0. Reworded questions gain most (test correctness 0.42 → 0.54). The cost is time: retrieval P99 9.9 s with the steps in sequence. Metadata headers in the answer's blocks did not help (E39).
- **What did not raise correctness further (dev, E43-E46):** of the 80 wrong dev answers, 39 had the answer's words in the context; the model hedged ("unconfirmed", "no single standard") or took a same-topic document's answer. HyDE for the vector search added no gold documents (E44). Claude Sonnet 5.6 as the answer model: correctness +1.8 points (−1.4 to +5.0) at 19 times the cost, and it still hedges (E45). A prompt rule to commit to the answer a block states: +3.2 points on normal questions, but confident wrong answers on the hidden-evidence set rose from 40-51 to 64 (E46). See Known limits.
- Run it: `python -m enterprise_qa.full_corpus embed`, `index-keyword`, `index-vectors`, then `retrieve run --split test --corpus full` and `full_corpus report --split test`.

### Phase 4: the app and latency under load

A FastAPI server streams each answer as server-sent events. The page is a chat layout with a conversation sidebar, streamed text, citation chips and a source panel that highlights the exact quote. The request path is async (D31). S2 and both answers start together, and S2 keeps one and cancels the other (A3, D30).

```mermaid
flowchart LR
    U[Browser] -->|POST /api/ask| S[FastAPI, async]
    S --> R[Search: embed, BM25 + k-NN,<br/>RRF, rerank]
    R --> P[S2 check + plain answer +<br/>candidates answer, in parallel]
    P -->|S2 picks one,<br/>cancels the other| T[Stream tokens]
    T --> Q[Quote calls in parallel]
    Q -->|sources, tokens, answer,<br/>quotes, done| U
```

| Load test, real APIs, laptop (locust, 300 dev questions) | Questions/s | First token P50 | First token P99 | End to end P99 |
| --- | ---: | ---: | ---: | ---: |
| Before A3, 12 users (E31) | 0.95 | 6.8 s | 14.0 s | 23.7 s |
| A3, 1 user (E32) | 0.11 | 5.7 s | 7.9 s | 15.7 s |
| A3, 24 users (E32) | 2.56 | 4.5 s | 9.5 s | 24.4 s |
| Async, 64 users, 30 s steps, fake rerank (E35) | 7.53 | 4.6 s | 8.6 s | 19.9 s |

| Our server alone, paid APIs faked | Questions/s at 96 users | End to end P99 |
| --- | ---: | ---: |
| Sync generator in FastAPI's thread pool (E33) | 3.02 | 43.8 s |
| **Async request path (E34)** | **9.76** | **19.1 s** |

The async server scaled linearly to 16.3 questions/s at 160 users (E34). The first limit with the real APIs is Anthropic's 10M input tokens a minute: about 5.2 questions/s sustained, at 32.2K input tokens per question. Cost is $0.0042 per question (E32). The capacity estimate for 10,000 users and what would fix each limit are in `docs/capacity-and-scale.md`.

**Permissions (D33, E36, E48).** A request may name a user, and then both searches are filtered by a per-document ACL *before* ranking, so the reranker and the answering model never see a chunk that user cannot open; a second check after fusion fails closed, and the document endpoint returns 404 for a forbidden document. The benchmark ships no permissions, so the ACLs are synthetic, derived from channels, mailboxes, projects and drives. On 846 dev (question, user) pairs and 294 attacks: 0 leaks. Filtering after the search instead left a one-group guest with nothing at all in 60% of pairs. Filtered k-NN runs at ef_search 1600, and exactly below 20,000 permitted chunks: recall@300 against exact search 0.97 / 0.95 / 1.00 for broad, typical and one-group users. With no user, retrieval is unchanged. On the full corpus (E49, 2.1M chunks, 97K users), the vector index carries each chunk's ACL: 0 leaks in 846 pairs and 390 attacks, filtered k-NN recall@300 0.99 / 0.98 / 1.00, and post-filtering would leave 67% of guests with nothing. The cost is k-NN time: 330 ms at P50 and 3.4 s at P99 filtered, against 59 ms unfiltered. Details in `docs/permissions.md`.

## What we learned so far

- **Search is the bottleneck, until the corpus is full of lookalikes.** On the subset, with every needed document in the top 5, 97% of answers are right; with none, 2%. On all 512K documents half the remaining errors had the answer in the context, and a larger answering model fixed only a few of them (E43, E45).
- **An answer can be cited, faithful and wrong.** If search returns the wrong document, the answer can quote it perfectly. Citation metrics only mean something next to correctness.
- **Keyword and meaning search miss different questions.** Fusing them adds 5-6 points of recall@10 on dev and test, mostly on questions that reword the document (0.54 to 0.74 on test). Fusing with a weak embedding model made things worse.
- **Approximate search can drop the best chunk, not only near-ties.** At ef_search 200, HNSW missed 4 gold chunks that exact search ranked first; ef_search 400 brought top-10 overlap with exact search to 99.5% for under 1 ms more.
- **"The gold document was in the context" is not "the answer was".** By document, the context held the gold 95.7% of the time on test; by chunk, every answer fact only 81.1%. Half the "false refusals with the evidence present" never saw the chunk with the answer.
- **A check can only move along the trade-off; a route can change it.** Two checks traded hallucinations for false refusals almost one for one. Acting on the conflict the check already saw (list the candidates) halved wrong answers on hidden evidence without new refusals.
- **98% agreement with a human hid a weak judge.** Nearly all labelled citations were right, so agreement could not show that the judge missed 37% of the wrong ones. Errors we planted on purpose did. After a prompt fix it caught 47 of 50 fresh ones.

More in `LEARNINGS.md`.

## Known limits

- **Caution against correctness.** The corpus holds drafts, proposals, superseded decisions and other customers' versions of the same topic, and they reach the context next to the right document. The answer step is cautious on purpose: it names competing candidates instead of picking one, which halved confident wrong answers when the evidence is missing (E28, D29). The same caution makes it hedge when the evidence is there. Committing to one answer gains about 3 points of correctness and raises confident wrong answers by a quarter or more (E46); a larger model does not remove the hedging (E45). Nothing reliable in the documents marks which version is authoritative, and "use the newest" did not help (E28). The system keeps the cautious side (D36).
- **Questions that need many documents.** Project and completeness questions need 3-9 documents; the 5,000-token context holds all of them for about half (E43). Tripling the context would raise that only to 0.55. These need retrieval that plans per part, which was not built.
- **The judge is somewhat strict on hedged answers.** It fails an answer that gives the gold fact and then adds a caveat. On 30 hedged dev answers the owner labelled, it agreed on 24 (0.80, kappa 0.61); 5 of the 18 it failed the owner calls correct, and 1 of the 12 it passed the owner calls wrong (E47). By the owner's reading dev correctness would be about 0.72-0.73 rather than 0.716; the reported numbers stay the judge's, as the benchmark's.
- **Latency of the full-corpus stack.** Retrieval P99 is 9.9 s with the steps in sequence (E42); the load tests (E31-E35) describe the stack before D34.

## Run it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, and API keys in `.env` (copy `.env.example`). Save the dataset's documents and questions as `documents.parquet` and `questions.parquet` in `data/raw/enterprise-rag-bench/` (source and licence in `DATA.md`).

```bash
uv sync
docker compose up -d
uv run python -m enterprise_qa.bm25 index
uv run python -m enterprise_qa.bm25 search
uv run python -m enterprise_qa.retrieval_metrics data/cache/retrieval/bm25-full.jsonl --split dev

# Phase 1 stack on the 50K subset (Voyage call; within its free tokens)
uv run --group embeddings python -m enterprise_qa.embed_eval subset voyage-4-lite
uv run python -m enterprise_qa.store_eval load opensearch
uv run python -m enterprise_qa.stack_eval run --split dev
uv run python -m enterprise_qa.stack_eval report

# These two call paid APIs. --dry-run shows the cost first.
uv run python -m enterprise_qa.answering data/cache/retrieval/bm25-full.jsonl --dry-run
uv run python -m enterprise_qa.judge run ANSWERS.jsonl --model gpt-6-luna --dry-run

uv run pytest

# The app (then open http://127.0.0.1:8000). QA_FAKE_APIS=1 runs it with every paid API faked, for $0.
uv run uvicorn enterprise_qa.server:app --port 8000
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
