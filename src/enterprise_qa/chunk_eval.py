"""Compare chunkings on the dev questions, by keyword search, by meaning, and both fused.

    uv run --group embeddings python -m enterprise_qa.chunk_eval search STRATEGY... [--force]
    uv run --group embeddings python -m enterprise_qa.chunk_eval report [--reference STRATEGY]

Two things are measured:
- Document recall: is a gold document among the first k? A document ranks where its best chunk does.
- Within a token budget: the model reads the best chunks until the budget is full. Small chunks
  fit many documents into the same budget, so counting chunks or documents alone would be unfair.
  `facts` is the share of the gold answer's words that this text holds, counting only text from
  gold documents and only words those documents contain. It is a free stand-in for a judge.
"""

import argparse
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from opensearchpy import OpenSearch
from opensearchpy.helpers import streaming_bulk
from pydantic import BaseModel

from enterprise_qa.bm25 import INDEX_BODY, connect, search_body
from enterprise_qa.chunking import STRATEGIES, Chunk, load_chunks, load_tokenizer, windows
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.retrieval_metrics import Scores, bootstrap_means, percentile, score
from enterprise_qa.schemas import Question, QuestionType

DEPTH = 300  # chunks kept per question
KS = (5, 10, 50)
BUDGETS = (2_000, 5_000)  # tokens; whole documents in a top 5 take about 5,300
RRF_K = 60
SEARCHES = ("bm25", "dense", "fused")
STOPWORDS = frozenset(
    "a an and are as at be been but by can did do does for from had has have how if in into is it "
    "its may more no not of on or should so such than that the their them then there these they "
    "this to up was were what when where which while who will with would".split()
)


class Ranking(BaseModel):
    """Chunks found for one question, best first."""

    question_id: str
    chunk_ids: list[str]
    latency_ms: float | None = None


def fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion: each list gives 1 / (k + rank) to what it found."""
    totals: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            totals[item] = totals.get(item, 0.0) + 1 / (k + rank)
    return sorted(totals, key=lambda item: (-totals[item], item))


def distinct[T](items: Iterable[T]) -> list[T]:
    return list(dict.fromkeys(items))


def content_words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - STOPWORDS


def fill_budget(chunks: Iterable[Chunk], budget: int) -> list[Chunk]:
    """The first chunks up to `budget` tokens, the last one cut to what still fits."""
    taken: list[Chunk] = []
    for chunk in chunks:
        if budget <= 0:
            break
        if chunk.tokens > budget:
            text = windows(chunk.text, budget, 0, load_tokenizer())[0]
            chunk = chunk.model_copy(update={"text": text, "tokens": budget})
        taken.append(chunk)
        budget -= chunk.tokens
    return taken


def facts_found(facts: Iterable[str], gold_text: str, context: str) -> float:
    """Mean over facts of the share of their words found, among words the gold documents have."""
    available, found = content_words(gold_text), content_words(context)
    wanted = [content_words(fact) & available for fact in facts]
    shares = [len(w & found) / len(w) for w in wanted if w]
    return sum(shares) / len(shares) if shares else 0.0


def score_ranking(
    question: Question,
    chunk_ids: Sequence[str],
    chunks: Mapping[str, Chunk],
    shown: Mapping[str, Chunk],
    gold_text: str,
) -> Scores:
    """`shown` holds what the model would read: the chunks themselves, or their parents."""
    found = [chunks[i] for i in chunk_ids]
    gold = set(question.gold_doc_ids)
    scores = score(distinct(c.doc_id for c in found), gold, KS)
    readable = [shown[i] for i in distinct(c.parent_id or c.chunk_id for c in found)]
    for budget in BUDGETS:
        context = fill_budget(readable, budget)
        ours = gold & {c.doc_id for c in context}
        text = "\n".join(c.text for c in context if c.doc_id in gold)
        scores[f"recall in {budget}"] = len(ours) / len(gold)
        scores[f"facts in {budget}"] = facts_found(question.answer_facts, gold_text, text)
    return scores


def dev_questions() -> list[Question]:
    ids = set(json.loads((load_config().paths.eval_sets / "split.json").read_text())["dev"])
    return [q for q in load_questions() if q.question_id in ids and q.gold_doc_ids]


def ranking_path(strategy: str, search: str) -> Path:
    return load_config().paths.cache / "retrieval" / "chunks" / f"{strategy}-{search}.jsonl"


def save(path: Path, rankings: Iterable[Ranking]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rankings))


def load_rankings(strategy: str, search: str) -> dict[str, Ranking]:
    if search == "fused":
        both = [load_rankings(strategy, s) for s in ("bm25", "dense")]
        return {
            q: Ranking(question_id=q, chunk_ids=fuse([r[q].chunk_ids for r in both])[:DEPTH])
            for q in both[0]
        }
    lines = ranking_path(strategy, search).read_text().splitlines()
    rankings = [Ranking.model_validate_json(line) for line in lines]
    return {r.question_id: r for r in rankings}


def index_chunks(client: OpenSearch, strategy: str, chunks: Sequence[Chunk]) -> str:
    """Rebuild the strategy's keyword index, so it can never be older than its chunks."""
    index, titled = f"chunks-{strategy}", STRATEGIES[strategy].titled
    client.indices.delete(index=index, ignore_unavailable=True)
    client.indices.create(index=index, body=INDEX_BODY)
    actions = (
        {"_index": index, "_id": c.chunk_id, "_source": {"text": c.titled if titled else c.text}}
        for c in chunks
    )
    for _ in streaming_bulk(client, actions, chunk_size=2_000):
        pass  # raises on any failure
    client.indices.refresh(index=index)
    if (count := client.count(index=index)["count"]) != len(chunks):
        raise SystemExit(f"{index} holds {count:,} chunks, expected {len(chunks):,}")
    return index


def search_bm25(strategy: str, chunks: Sequence[Chunk], questions: Sequence[Question]) -> None:
    client = connect()
    index = index_chunks(client, strategy, chunks)
    for q in questions[:20]:  # warm up, untimed
        client.search(index=index, body=search_body(q.question, DEPTH))
    rankings = []
    for q in questions:
        start = time.perf_counter()
        hits = client.search(index=index, body=search_body(q.question, DEPTH))["hits"]["hits"]
        latency = (time.perf_counter() - start) * 1000
        ids = [hit["_id"] for hit in hits]
        rankings.append(Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency))
    save(ranking_path(strategy, "bm25"), rankings)


def search_dense(strategy: str, chunks: Sequence[Chunk], questions: Sequence[Question]) -> None:
    import numpy as np

    from enterprise_qa.dense import Embedder, top_k, vectors_path

    config = load_config().chunking
    vectors = np.load(vectors_path(strategy, config.model))
    if len(vectors) != len(chunks):
        raise SystemExit(f"{strategy}: {len(vectors):,} vectors for {len(chunks):,} chunks")
    queries = Embedder(config.model).encode([q.question for q in questions], config.query_prefix)
    rankings = []
    for q, query in zip(questions, queries, strict=True):
        start = time.perf_counter()
        rows, _ = top_k(vectors, query, DEPTH)
        latency = (time.perf_counter() - start) * 1000
        ids = [chunks[row].chunk_id for row in rows]
        rankings.append(Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency))
    save(ranking_path(strategy, "dense"), rankings)


def score_strategy(strategy: str, questions: Sequence[Question]) -> dict[str, dict[str, Scores]]:
    """Scores of every question under each kind of search."""
    wanted = {d for q in questions for d in q.gold_doc_ids}
    gold_texts = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in wanted}
    chunks = {c.chunk_id: c for c in load_chunks(strategy)}
    shown = {c.chunk_id: c for c in load_chunks("blocks-400")} if _has_parents(strategy) else chunks
    results = {}
    for search in SEARCHES:
        rankings = load_rankings(strategy, search)
        results[search] = {
            q.question_id: score_ranking(
                q,
                rankings[q.question_id].chunk_ids,
                chunks,
                shown,
                "\n".join(gold_texts[d] for d in q.gold_doc_ids),
            )
            for q in questions
        }
    return results


def _has_parents(strategy: str) -> bool:
    if (size := STRATEGIES[strategy].parent) is None:
        return False
    if size != STRATEGIES["blocks-400"].size:
        raise ValueError("parents are read from blocks-400, so they must have its size")
    return True


def report(strategies: Sequence[str], reference: str) -> dict:
    questions = dev_questions()
    scores = {s: score_strategy(s, questions) for s in strategies}
    metrics = ["recall@5", "recall@10", "recall@50", "mrr"]
    metrics += [f"{m} in {b}" for b in BUDGETS for m in ("recall", "facts")]
    result: dict = {"questions": len(questions), "reference": reference, "searches": {}}
    for search in SEARCHES:
        print(f"\n### {search}, {len(questions)} dev questions\n")
        print("| chunking | " + " | ".join(metrics) + " |\n" + "| --- " * (len(metrics) + 1) + "|")
        means, differences, by_type = {}, {}, {}
        for s in strategies:
            rows = list(scores[s][search].values())
            means[s] = {m: e.model_dump() for m, e in bootstrap_means(rows, 2_000, 0).items()}
            print(f"| {s} | " + " | ".join(f"{means[s][m]['mean']:.3f}" for m in metrics) + " |")
            if s != reference:
                base = scores[reference][search]
                gaps = [
                    {m: row[m] - base[q][m] for m in row} for q, row in scores[s][search].items()
                ]
                differences[s] = {
                    m: e.model_dump() for m, e in bootstrap_means(gaps, 2_000, 0).items()
                }
            types: dict[QuestionType, list[float]] = {}
            for q in questions:
                value = scores[s][search][q.question_id]["recall@10"]
                types.setdefault(q.question_type, []).append(value)
            by_type[s] = {t: sum(v) / len(v) for t, v in types.items()}
        print(f"\nDifference from {reference} (95% interval of the paired difference)\n")
        columns = ("recall@10", "facts in 2000", "facts in 5000")
        print("| chunking | " + " | ".join(columns) + " |\n" + "| --- " * 4 + "|")
        for s, d in differences.items():
            cells = [
                f"{d[m]['mean']:+.3f} ({d[m]['low']:+.3f} to {d[m]['high']:+.3f})" for m in columns
            ]
            print(f"| {s} | " + " | ".join(cells) + " |")
        print("\nrecall@10 by question type\n")
        names = sorted(next(iter(by_type.values())))
        print("| chunking | " + " | ".join(names) + " |\n" + "| --- " * (len(names) + 1) + "|")
        for s in strategies:
            print(f"| {s} | " + " | ".join(f"{by_type[s][t]:.3f}" for t in names) + " |")
        result["searches"][search] = {
            "means": means, "differences": differences, "recall@10 by type": by_type,
        }  # fmt: skip
    print("\n### Search time\n\n| chunking | search | P50 ms | P95 ms |\n| --- | --- | --- | --- |")
    for s in strategies:
        for search in ("bm25", "dense"):
            times = [r.latency_ms or 0.0 for r in load_rankings(s, search).values()]
            print(f"| {s} | {search} | {percentile(times, 50):.0f} | {percentile(times, 95):.0f} |")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="compare chunkings on the dev questions")
    commands = cli.add_subparsers(dest="command", required=True)
    find = commands.add_parser("search", help="rank chunks for every dev question")
    find.add_argument("strategies", nargs="+", choices=STRATEGIES)
    find.add_argument("--force", action="store_true")
    show = commands.add_parser("report", help="score the saved rankings")
    show.add_argument("--reference", choices=STRATEGIES, default="fixed-400")
    show.add_argument("--json", type=Path)
    args = cli.parse_args()

    if args.command == "search":
        questions = dev_questions()
        for strategy in args.strategies:
            chunks = None
            for search, run in (("bm25", search_bm25), ("dense", search_dense)):
                if ranking_path(strategy, search).exists() and not args.force:
                    print(f"{strategy} {search}: already searched, skipping")
                    continue
                chunks = chunks or load_chunks(strategy)
                run(strategy, chunks, questions)
                print(f"{strategy} {search}: done", flush=True)
        return
    ready = [s for s in STRATEGIES if all(ranking_path(s, x).exists() for x in ("bm25", "dense"))]
    result = report(ready, args.reference)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
