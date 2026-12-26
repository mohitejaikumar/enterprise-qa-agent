"""The chosen retrieval stack (D20-D25), one call per question, as the app will run it.

    uv run python -m enterprise_qa.retrieve run --split dev
    uv run python -m enterprise_qa.retrieve check --split dev

For each question: embed it with voyage-4-lite; BM25 over metadata header + title + text and
HNSW k-NN, top 300 each; plain RRF; rerank-3-lite reads header + title + text of the fused top
100. Unlike the experiment modules, this runs every question of a split, including those
without gold documents, which Phase 3 needs for "I don't know". Rankings and per-step latency
go to data/cache/retrieve/SPLIT.jsonl; a rerun skips questions already done.

`check` compares the rankings with the experiment's cached ones (E15, E16), which embedded the
questions in one batch instead of one at a time.
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from enterprise_qa.bm25 import connect, search_body
from enterprise_qa.chunk_eval import DEPTH, fuse
from enterprise_qa.chunking import load_chunks
from enterprise_qa.config import ROOT, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.embed_eval import MODELS, embedder, encode_queries
from enterprise_qa.eval_sets import load_split
from enterprise_qa.meta_eval import BASE, DEPTH_RERANK, FINAL, MODEL, headers, with_header
from enterprise_qa.meta_eval import cache as meta_cache
from enterprise_qa.rerank_eval import reorder, reranker
from enterprise_qa.retrieval_metrics import percentile
from enterprise_qa.schemas import Question
from enterprise_qa.stack_eval import EF_SEARCH, PRECISION

STEPS = ("embed", "bm25", "knn", "rerank", "total")


class Retrieved(BaseModel):
    question_id: str
    chunk_ids: list[str]  # reranked top 100, then the rest of the fused top 300
    latency_ms: dict[str, float]
    rerank_tokens: int = 0


class Retriever:
    """Holds the clients, chunks and headers, so each question costs only its searches."""

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        self.client = connect()
        self.chunks = {c.chunk_id: c for c in load_chunks(BASE)}
        self.heads = headers()
        self.keyword = f"chunks-{BASE}-meta"
        self.vector = f"vectors-{BASE}-{PRECISION}"
        for index, fix in (
            (self.keyword, "meta_eval run"),
            (self.vector, f"stack_eval build --chunks {BASE}"),
        ):
            if not self.client.indices.exists(index=index):
                raise SystemExit(f"{index} is missing: run `python -m enterprise_qa.{fix}`")
            if (count := self.client.count(index=index)["count"]) != len(self.chunks):
                raise SystemExit(f"{index} holds {count:,} chunks, expected {len(self.chunks):,}")
        self.client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{self.vector}")
        self.model = MODELS[load_config().embedding.model]
        self.encoder = embedder(self.model)
        self.score = reranker(MODEL)

    def search(self, question: str) -> tuple[list[str], dict[str, float], int]:
        ms: dict[str, float] = {}
        start = time.perf_counter()

        def lap(step: str, began: float) -> float:
            now = time.perf_counter()
            ms[step] = (now - began) * 1000
            return now

        vector = encode_queries(self.model, self.encoder, [question])[0]
        t = lap("embed", start)
        body = search_body(question, DEPTH)
        bm25 = [h["_id"] for h in self.client.search(index=self.keyword, body=body)["hits"]["hits"]]
        t = lap("bm25", t)
        knn = {"vector": vector.tolist(), "k": DEPTH, "method_parameters": {"ef_search": EF_SEARCH}}
        body = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
        dense = [h["_id"] for h in self.client.search(index=self.vector, body=body)["hits"]["hits"]]
        t = lap("knn", t)
        fused = fuse([bm25, dense])[:DEPTH]
        texts = [with_header(self.chunks[i], self.heads) for i in fused[:DEPTH_RERANK]]
        order = reorder(fused, self.score(question, texts), DEPTH_RERANK)
        lap("rerank", t)
        ms["total"] = (time.perf_counter() - start) * 1000
        return order, ms, getattr(self.score, "last_tokens", 0)


class AsyncRetriever:
    """Retriever.search without blocking, for the app: the same steps, settings and order.

    OpenSearch is called over its REST API and Voyage over httpx, both with async clients, so a
    request waiting on them holds no thread. `embed` and `rerank` can be swapped (fakes.py).
    """

    def __init__(self, base: Retriever) -> None:
        import httpx

        self.chunks, self.heads = base.chunks, base.heads
        self.keyword, self.vector = base.keyword, base.vector
        self.encoder, self.scorer = base.encoder, base.score
        self.opensearch = httpx.AsyncClient(base_url=load_config().bm25.url, timeout=120)
        auth = {"Authorization": base.score.client.headers["Authorization"]}
        self.voyage = httpx.AsyncClient(headers=auth, timeout=60)

    async def embed(self, question: str):
        return await self.encoder.aencode_query(question, self.voyage)

    async def rerank(self, question: str, texts: Sequence[str]) -> list[float]:
        return await self.scorer.ascore(question, texts, self.voyage)

    async def _ids(self, index: str, body: dict) -> list[str]:
        response = await self.opensearch.post(f"/{index}/_search", json=body)
        response.raise_for_status()
        return [h["_id"] for h in response.json()["hits"]["hits"]]

    async def search(self, question: str) -> tuple[list[str], dict[str, float], int]:
        ms: dict[str, float] = {}
        start = time.perf_counter()

        def lap(step: str, began: float) -> float:
            now = time.perf_counter()
            ms[step] = (now - began) * 1000
            return now

        vector = await self.embed(question)
        t = lap("embed", start)
        bm25 = await self._ids(self.keyword, search_body(question, DEPTH))
        t = lap("bm25", t)
        knn = {"vector": vector.tolist(), "k": DEPTH, "method_parameters": {"ef_search": EF_SEARCH}}
        body = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
        dense = await self._ids(self.vector, body)
        t = lap("knn", t)
        fused = fuse([bm25, dense])[:DEPTH]
        texts = [with_header(self.chunks[i], self.heads) for i in fused[:DEPTH_RERANK]]
        order = reorder(fused, await self.rerank(question, texts), DEPTH_RERANK)
        lap("rerank", t)
        ms["total"] = (time.perf_counter() - start) * 1000
        return order, ms, getattr(self.scorer, "last_tokens", 0)


def cache() -> Path:
    return load_config().paths.cache / "retrieve"


def split_all(split: str) -> list[Question]:
    """Every question of a split, with or without gold documents, in id order."""
    ids = set(load_split()[split])
    return [q for q in load_questions() if q.question_id in ids]


def load(split: str) -> dict[str, Retrieved]:
    path = cache() / f"{split}.jsonl"
    if not path.exists():
        return {}
    rows = (Retrieved.model_validate_json(line) for line in path.read_text().splitlines())
    return {r.question_id: r for r in rows}


def run(split: str) -> None:
    questions = split_all(split)
    done = load(split)
    todo = [q for q in questions if q.question_id not in done]
    if not todo:
        print(f"{split}: all {len(questions)} questions already retrieved")
        return
    retriever = Retriever()
    retriever.search(todo[0].question)  # warm-up, untimed
    path = cache() / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for i, q in enumerate(todo, start=1):
            ids, ms, tokens = retriever.search(q.question)
            row = Retrieved(question_id=q.question_id, chunk_ids=ids, latency_ms=ms)
            row.rerank_tokens = tokens
            out.write(row.model_dump_json() + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"{split}: {i} of {len(todo)}", flush=True)
    print(f"{split}: {len(todo)} questions retrieved, {len(questions)} in all")


def latency_table(rows: Sequence[Retrieved]) -> dict[str, dict[str, float]]:
    table = {}
    for step in STEPS:
        values = [r.latency_ms[step] for r in rows]
        table[step] = {f"p{p}": percentile(values, p) for p in (50, 95, 99)}
    return table


def check(split: str) -> dict:
    """Overlap with the experiment's rankings, and per-step latency."""
    rows = load(split)
    cached_path = meta_cache() / f"{split}-{FINAL}-{MODEL}-top{DEPTH_RERANK}.jsonl"
    cached = {
        r["question_id"]: r["chunk_ids"]
        for r in map(json.loads, cached_path.read_text().splitlines())
    }
    shared = [q for q in cached if q in rows]
    top10 = [len(set(rows[q].chunk_ids[:10]) & set(cached[q][:10])) / 10 for q in shared]
    same_first = sum(rows[q].chunk_ids[0] == cached[q][0] for q in shared)
    lat = latency_table(list(rows.values()))
    print(f"{split}: {len(rows)} questions retrieved, {len(shared)} also in the experiment")
    print(
        f"top-10 overlap with the experiment {sum(top10) / len(top10):.3f}; same first chunk "
        f"{same_first} of {len(shared)}"
    )
    print("\n| step | P50 ms | P95 ms | P99 ms |\n| --- | ---: | ---: | ---: |")
    for step, v in lat.items():
        print(f"| {step} | " + " | ".join(f"{x:,.0f}" for x in v.values()) + " |")
    tokens = sum(r.rerank_tokens for r in rows.values()) / len(rows)
    print(f"\nrerank tokens per question {tokens:,.0f}")
    result = {
        "questions": len(rows),
        "top10_overlap": sum(top10) / len(top10),
        "same_first": same_first,
        "shared": len(shared),
        "latency_ms": lat,
        "rerank_tokens_per_question": tokens,
    }
    path = load_config().paths.cache / "metrics" / f"retrieve-{split}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="the chosen retrieval stack, every question")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("run", "check"):
        command = commands.add_parser(name)
        command.add_argument("--split", default="dev", choices=("dev", "test"))
    args = cli.parse_args()
    run(args.split) if args.command == "run" else check(args.split)


if __name__ == "__main__":
    main()
