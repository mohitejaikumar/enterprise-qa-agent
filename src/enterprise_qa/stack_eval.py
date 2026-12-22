"""Run the chosen retrieval stack end to end through OpenSearch, for the dev or the test questions.

    uv run python -m enterprise_qa.stack_eval run --split dev|test
    uv run python -m enterprise_qa.stack_eval report

The stack is the one Gates B-D chose: `blocks-400` chunks with titles (D20), voyage-4-lite
vectors (D21) in OpenSearch's faiss HNSW in fp16 with ef_search 400 (D22), BM25 on the same
chunks, and the two fused by reciprocal rank. Both searches go to the server, so the times
include the network hop that the in-process comparisons left out.
"""

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from enterprise_qa.bm25 import connect, search_body
from enterprise_qa.chunk_eval import (
    BUDGETS,
    DEPTH,
    Ranking,
    fuse,
    index_chunks,
    score_ranking,
)
from enterprise_qa.chunking import STRATEGIES, load_chunks
from enterprise_qa.config import ROOT, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.embed_eval import MODELS, SUBSET_STRATEGY, embedder, encode_queries
from enterprise_qa.retrieval_metrics import Scores, bootstrap_means, percentile
from enterprise_qa.schemas import Question

EF_SEARCH = 400
PRECISION = "fp16"
SEARCHES = ("bm25", "dense", "fused")
METRICS = ("recall@5", "recall@10", "recall@50", "mrr") + tuple(f"facts in {b}" for b in BUDGETS)
SPLITS = ("dev", "test")


def cache() -> Path:
    return load_config().paths.cache / "stack"


def runs_dir(chunks: str = SUBSET_STRATEGY) -> Path:
    """Rankings of the chosen chunks sit at the top; other chunk sets get a folder each."""
    return cache() if chunks == SUBSET_STRATEGY else cache() / chunks


def split_questions(split: str) -> list[Question]:
    """Questions of one split that have gold documents."""
    ids = set(json.loads((load_config().paths.eval_sets / "split.json").read_text())[split])
    return [q for q in load_questions() if q.question_id in ids and q.gold_doc_ids]


def question_vectors(split: str, questions: Sequence[Question]) -> np.ndarray:
    """Embedded once per split and cached; dev reuses the vectors of E10 and E11."""
    name = load_config().embedding.model
    path = load_config().paths.cache / "vectors" / f"{split}-questions--{name}.npy"
    if path.exists():
        vectors = np.load(path)
        if len(vectors) != len(questions):
            raise SystemExit(f"{path.name}: {len(vectors)} vectors for {len(questions)} questions")
        return vectors
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    model = MODELS[name]
    vectors = encode_queries(model, embedder(model), [q.question for q in questions])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def keyword_index(client, chunks, name: str = SUBSET_STRATEGY) -> str:
    """The BM25 index of Gate B, rebuilt only if it is missing or out of step with the chunks."""
    index = f"chunks-{name}"
    if client.indices.exists(index=index) and client.count(index=index)["count"] == len(chunks):
        return index
    return index_chunks(client, index, chunks, STRATEGIES[name].titled)


def timed(questions: Sequence[Question], search: Callable[[int], list[str]]) -> list[Ranking]:
    for i in range(min(20, len(questions))):  # warm up, untimed
        search(i)
    rankings = []
    for i, q in enumerate(questions):
        start = time.perf_counter()
        ids = search(i)
        latency = (time.perf_counter() - start) * 1000
        rankings.append(Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency))
    return rankings


def run(split: str, name: str = SUBSET_STRATEGY) -> None:
    questions = split_questions(split)
    chunks = load_chunks(name)
    queries = question_vectors(split, questions)
    client = connect()
    keyword = keyword_index(client, chunks, name)
    vector = f"vectors-{name}-{PRECISION}"
    if not client.indices.exists(index=vector):
        raise SystemExit(f"{vector} is missing: run `stack_eval build --chunks {name}` first")
    client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{vector}")

    def bm25(i: int) -> list[str]:
        hits = client.search(index=keyword, body=search_body(questions[i].question, DEPTH))
        return [h["_id"] for h in hits["hits"]["hits"]]

    def dense(i: int) -> list[str]:
        knn = {
            "vector": queries[i].tolist(),
            "k": DEPTH,
            "method_parameters": {"ef_search": EF_SEARCH},
        }
        body = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
        return [h["_id"] for h in client.search(index=vector, body=body)["hits"]["hits"]]

    out = runs_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    for name, search in (("bm25", bm25), ("dense", dense)):
        rankings = timed(questions, search)
        if short := [r.question_id for r in rankings if len(r.chunk_ids) < DEPTH]:
            raise SystemExit(f"{name}: fewer than {DEPTH} chunks for {short[:5]}")
        path = out / f"{split}-{name}.jsonl"
        path.write_text("".join(r.model_dump_json() + "\n" for r in rankings))
        print(f"{split} {name}: {len(rankings)} questions", flush=True)


def build(name: str) -> None:
    """Vectors for a chunk set, reusing those of unchanged chunks, loaded into an fp16 index."""
    from enterprise_qa.embed_eval import strategy_vectors
    from enterprise_qa.store_eval import chunk_sources, load_opensearch

    chunks = load_chunks(name)
    vectors = strategy_vectors(name)
    stats = load_opensearch(chunks, chunk_sources(chunks), vectors, name, (PRECISION,))
    print(f"{name}: {stats}")


def load(split: str, search: str, name: str = SUBSET_STRATEGY) -> dict[str, Ranking]:
    if search == "fused":
        both = [load(split, s, name) for s in ("bm25", "dense")]
        return {
            q: Ranking(question_id=q, chunk_ids=fuse([r[q].chunk_ids for r in both])[:DEPTH])
            for q in both[0]
        }
    lines = (runs_dir(name) / f"{split}-{search}.jsonl").read_text().splitlines()
    return {r.question_id: r for r in map(Ranking.model_validate_json, lines)}


def split_scores(split: str) -> dict[str, dict[str, Scores]]:
    questions = split_questions(split)
    wanted = {d for q in questions for d in q.gold_doc_ids}
    gold = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in wanted}
    chunks = {c.chunk_id: c for c in load_chunks(SUBSET_STRATEGY)}
    scores: dict[str, dict[str, Scores]] = {}
    for search in SEARCHES:
        rankings = load(split, search)
        scores[search] = {
            q.question_id: score_ranking(
                q,
                rankings[q.question_id].chunk_ids,
                chunks,
                chunks,
                "\n".join(gold[d] for d in q.gold_doc_ids),
            )
            for q in questions
        }
    return scores


def latency(split: str) -> dict[str, dict[str, float]]:
    """Server round trips per search. Fused adds both, as if run one after the other."""
    times = {s: [r.latency_ms or 0.0 for r in load(split, s).values()] for s in ("bm25", "dense")}
    times["fused"] = [a + b for a, b in zip(times["bm25"], times["dense"], strict=True)]
    return {s: {f"p{p}_ms": percentile(v, p) for p in (50, 95, 99)} for s, v in times.items()}


def report() -> dict:
    result: dict = {"splits": {}}
    for split in SPLITS:
        if not (cache() / f"{split}-dense.jsonl").exists():
            continue  # not run yet
        questions = split_questions(split)
        scores = split_scores(split)
        types = sorted({q.question_type for q in questions})
        entry: dict = {"questions": len(questions), "latency": latency(split), "searches": {}}
        for search in SEARCHES:
            rows = [scores[search][q.question_id] for q in questions]
            means = {m: e.model_dump() for m, e in bootstrap_means(rows, 2_000, 0).items()}
            by_type = {}
            for t in types:
                values = [
                    scores[search][q.question_id]["recall@10"]
                    for q in questions
                    if q.question_type == t
                ]
                by_type[t] = {"n": len(values), "recall@10": sum(values) / len(values)}
            gaps = [
                {m: scores[search][q][m] - scores["bm25"][q][m] for m in METRICS}
                for q in scores[search]
            ]
            gain = {m: e.model_dump() for m, e in bootstrap_means(gaps, 2_000, 0).items()}
            entry["searches"][search] = {"means": means, "by type": by_type, "vs bm25": gain}
        result["splits"][split] = entry
    path = load_config().paths.cache / "metrics" / "stack.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print_report(result)
    return result


def print_report(result: dict) -> None:
    for split, entry in result["splits"].items():
        print(f"\n### {split}, {entry['questions']} questions\n")
        print("| search | " + " | ".join(METRICS) + " | P50 ms | P95 ms | P99 ms |")
        print("| --- " * (len(METRICS) + 4) + "|")
        for search, s in entry["searches"].items():
            cells = [f"{s['means'][m]['mean']:.3f}" for m in METRICS]
            lat = entry["latency"][search]
            cells += [f"{lat[k]:.1f}" for k in ("p50_ms", "p95_ms", "p99_ms")]
            print(f"| {search} | " + " | ".join(cells) + " |")
        fused = entry["searches"]["fused"]
        print("\nfused minus bm25 (95% interval of the paired difference)\n")
        for m in ("recall@10", "mrr", "facts in 5000"):
            g = fused["vs bm25"][m]
            print(f"- {m}: {g['mean']:+.3f} ({g['low']:+.3f} to {g['high']:+.3f})")
        print("\nrecall@10 by question type\n")
        print("| type | n | bm25 | dense | fused |\n| --- | ---: | ---: | ---: | ---: |")
        for t, v in fused["by type"].items():
            row = [f"{entry['searches'][s]['by type'][t]['recall@10']:.3f}" for s in SEARCHES]
            print(f"| {t} | {v['n']} | " + " | ".join(row) + " |")


def main() -> None:
    cli = argparse.ArgumentParser(description="run the chosen retrieval stack on one split")
    commands = cli.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="search every question of the split in OpenSearch")
    go.add_argument("--split", choices=SPLITS, required=True)
    go.add_argument("--chunks", default=SUBSET_STRATEGY, choices=sorted(STRATEGIES))
    make = commands.add_parser("build", help="embed a chunk set and load its vector index")
    make.add_argument("--chunks", required=True, choices=sorted(STRATEGIES))
    commands.add_parser("report", help="score the splits that were run and print the tables")
    args = cli.parse_args()
    if args.command == "run":
        run(args.split, args.chunks)
    elif args.command == "build":
        build(args.chunks)
    else:
        report()


if __name__ == "__main__":
    main()
