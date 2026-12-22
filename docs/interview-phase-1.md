# Phase 1 interview answers

Model answers to the five end-of-phase questions on ingestion (parsing, chunking, embeddings, vector store). Numbers come from `EVALS.md` (E7-E12) and `DECISIONS.md` (D20-D22). Say them in your own words; the numbers are what make them credible.

## 1. Chunking: fixed, blocks and semantic tied. Why `blocks-400`, and where did whole documents lose?

**Answer.** On recall the three could not be told apart: fused recall@10 0.811 (fixed 400 with 60 overlap), 0.788 (`blocks-400`), 0.790 (semantic), with intervals of about ±3 points. So the decision rested on citations.
- `blocks-400` starts every chunk at a message or section boundary and keeps its author, time and headings. A citation points to a whole message, not half a sentence.
- Fixed windows cut through messages.
- Semantic chunking needs an extra embedding pass and can still cut inside a message.

**Where whole documents lost.** On the share of answer words that fit in a 5,000-token budget: −6.8 points. One long document eats the budget and pushes out other needed documents. E8 confirmed this with a model that reads whole documents.

**Also measured.** Dropping the title from each chunk cost 5.6 points of answer words, so every chunk starts with its document's title. Chunks of 128 tokens lost 5.5 points of recall@10.

## 2. voyage-4 was better alone. Why voyage-4-lite, and when would you reverse it?

**Answer.** We search with BM25 and vectors fused, and there the two tie:
- fused recall@10: lite minus voyage-4 is −0.004 (−0.016 to +0.008), so zero;
- answer words in 5,000 tokens: lite is 1 point behind;
- full corpus: about $10 for lite against about $33 for voyage-4.

voyage-4's +2 points of dense recall only show when the vector search runs alone.

**Reverse it when:**
1. fusion is dropped and vectors are searched alone: use voyage-4;
2. the budget grows and each point of answer quality is worth paying for;
3. data may not leave the company: self-host harrier-0.6b, measured 3 points lower.

Changing the model means embedding every chunk again, so this is not a cheap decision to undo.

## 3. Fusing with bge-small lowered recall; fusing with voyage raised it. Why? RRF in one line.

**RRF.** Each document's score is the sum over lists of 1 / (60 + its rank in that list). Documents that both lists rank high win.

**Why it fell.** RRF gives both lists equal weight. bge-small was weak, so its wrong chunks got good ranks and pushed BM25's right answers down: recall@10 went from 0.804 to 0.788.

**Why it rose.** voyage-4-lite is about as good as BM25 on its own (0.783 against 0.804), and it gets *different* questions right: BM25 matches words, voyage matches meaning. On "semantic" questions, which reword the document, fused recall@10 went from 0.540 to 0.740 on test.

**Lesson.** Fusion helps only when both lists are good and make different mistakes.

## 4. M, ef_construction and ef_search: what is the difference, and why tune only ef_search?

| Knob | What it is | When it is set | Cost of raising it |
|---|---|---|---|
| M | links per node in the graph | at build | longer build, a little more memory (~3% from 16 to 32) |
| ef_construction | candidates kept while building | at build | longer build, better graph |
| ef_search | candidates kept while searching | per query | a little latency, no rebuild |

**Why only ef_search.** It is free to change; M or ef_construction needs a rebuild of about 4 minutes on the subset each time. At ef_search 400 the index matched exact search on 99.5% of the top 10, and fused recall@10 was 0.857 against 0.859 for exact search. Only 0.002 was left to gain.

**If asked "why didn't you sweep M?"** "M=16 is the default in both stores, and ef_construction=128 is just above the defaults. ef_search alone closed the gap with exact search, so sweeping M had nothing to win. On the full 2.1M chunks I would check overlap again, raise ef_search first, and try M=32 if overlap still falls short." Say plainly that it was not swept.

## 5. Why does a filter lower HNSW's recall, and how did the stores handle it?

**Answer.** The graph is built over *all* chunks. A filter like "Jira only" makes 98.5% of nodes ineligible, because Jira holds only 1.5% of chunks. Two problems follow:
- **Broken paths.** The search still has to walk through other chunks, and its candidate list (ef) fills with chunks the filter will throw away.
- **Post-filtering starves the list.** Take the top 100 first and filter afterwards, and maybe 2 survive.

**How each store handled it** (overlap@10 with exact search, P95):

| Store | Method | Result |
|---|---|---|
| OpenSearch, ef_search 400 | applies the filter while walking the graph | 0.988, 10.2 ms |
| pgvector, ef_search 200 | iterative scan: keeps scanning until enough rows match | 0.958, 37 ms |
| pgvector, ef_search 400 | same | 0.998, 103 ms |
| exact (numpy) | filter first, then compare with every remaining vector | 1.000, 15 ms |

**A good point to add.** When a filter is very tight (1.5% of 208K is about 3K vectors), exact search is cheap. OpenSearch can switch to exact search on its own in that case.

**Why it matters in a real company.** Permissions (ACLs) are filters too: each user may only see their own documents. That is part of why OpenSearch was the right choice for Phase 4.

**Be honest about.** With a filter at ef_search 100, OpenSearch's P99 was 243-261 ms, and the cause was not checked.
