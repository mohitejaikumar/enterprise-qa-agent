"""The chosen retrieval stack (D20-D25), one call per question, as the app will run it.

    uv run python -m enterprise_qa.retrieve run --split dev [--corpus full]
    uv run python -m enterprise_qa.retrieve check --split dev

For each question: embed it with voyage-4-lite; BM25 over metadata header + title + text and
HNSW k-NN, top 300 each; plain RRF; rerank-3-lite reads header + title + text of the fused top
100. Unlike the experiment modules, this runs every question of a split, including those
without gold documents, which Phase 3 needs for "I don't know". Rankings and per-step latency
go to data/cache/retrieve/SPLIT.jsonl; a rerun skips questions already done. `--corpus full`
searches all 511,962 documents with the same stack (full_corpus.py, E37) and writes
full-SPLIT.jsonl.

`check` compares the rankings with the experiment's cached ones (E15, E16), which embedded the
questions in one batch instead of one at a time.

With `[retrieval] rewrite` on (D34), Claude Haiku first writes two or three extra queries
(rewrite.py); the question and each query go through BM25 and k-NN, and plain RRF fuses all the
lists. `rerank_depth` sets how many fused chunks the reranker reads (300 since D34, 100 before).
A run with either setting changed writes to its own file (`run_file`), so E37's runs stay.

`search(question, user=...)` searches only what that user may read (acl.py, D33): both
searches are filtered before ranking, k-NN at `[acl] filtered_ef_search` (1600), so the
reranker and the answering model never see a forbidden chunk. With no user, the indices and
request bodies are exactly the evaluated ones.
"""

import argparse
import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from enterprise_qa import tracing
from enterprise_qa.acl import Permissions, Scope, connect_permissions, side_index, with_filter
from enterprise_qa.bm25 import connect, search_body
from enterprise_qa.chunk_eval import DEPTH, fuse
from enterprise_qa.chunking import Chunk, load_chunks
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
    queries: list[str] = []  # the rewrite's extra queries (D34)
    rewrite_error: str = ""  # set when the rewrite failed and the question was searched alone


class Retriever:
    """Holds the clients, chunks and headers, so each question costs only its searches."""

    def __init__(
        self, corpus: str = "subset", rewrite: bool | None = None, depth: int | None = None
    ) -> None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        settings = load_config().retrieval
        self.rewrite = settings.rewrite if rewrite is None else rewrite
        self.depth = depth or settings.rerank_depth
        self.rewriter = None
        if self.rewrite:
            from enterprise_qa.rewrite import Rewriter

            self.rewriter = Rewriter()
        self.last_rewrite: tuple[list[str], str] = ([], "")  # (queries, error) of the last search
        self.client = connect()
        self.corpus = corpus
        if corpus == "full":
            from enterprise_qa import full_corpus

            self.chunks = {c.chunk_id: c for c in load_chunks(full_corpus.FULL)}
            self.heads = full_corpus.full_headers()
            self.keyword = full_corpus.keyword_index_name()
            self.vector = full_corpus.vector_index_name()
        else:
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
        self.permissions: Permissions | None = None  # loaded on the first search with a user

    def scope(self, user: str | None) -> Scope | None:
        """What `user` may read; None (no user) searches everything, as the evals do."""
        if user is None:
            return None
        if self.permissions is None:
            chunk_docs = {i: c.doc_id for i, c in self.chunks.items()}
            self.permissions = connect_permissions(
                self.client, self.keyword, self.vector, chunk_docs, self.corpus
            )
        return self.permissions.scope(user)

    def bodies(self, question: str, vector, scope: Scope | None) -> tuple[str, dict, dict]:
        """(keyword index, BM25 body, k-NN body). A scope filters both, before ranking."""
        body = search_body(question, DEPTH)
        knn = {"vector": vector.tolist(), "k": DEPTH, "method_parameters": {"ef_search": EF_SEARCH}}
        if scope is None:
            dense = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
            return self.keyword, body, dense
        body = {**body, "query": with_filter(body["query"], scope.keyword_filter)}
        knn["filter"] = scope.vector_filter
        knn["method_parameters"] = {"ef_search": load_config().acl.filtered_ef_search}
        dense = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
        return side_index(self.keyword), body, dense

    def ranked(self, question: str, vector, scope: Scope | None, lap=None) -> list[str]:
        """BM25 and k-NN top 300 each, fused by RRF. A scope filters both and checks the result."""
        keyword, body, dense_body = self.bodies(question, vector, scope)
        bm25 = [h["_id"] for h in self.client.search(index=keyword, body=body)["hits"]["hits"]]
        if lap:
            lap("bm25")
        hits = self.client.search(index=self.vector, body=dense_body)["hits"]["hits"]
        if lap:
            lap("knn")
        return checked(fuse([bm25, [h["_id"] for h in hits]])[:DEPTH], scope, self.chunks)

    def search(
        self, question: str, user: str | None = None
    ) -> tuple[list[str], dict[str, float], int]:
        lap = Stopwatch()
        ms = lap.ms
        scope = self.scope(user)
        if scope is not None:
            lap("acl")
        queries, error = [], ""
        if self.rewriter is not None:
            queries, _, error = self.rewriter(question)
            lap("rewrite")
        self.last_rewrite = (queries, error)
        texts = [question, *queries]
        vectors = encode_queries(self.model, self.encoder, texts)
        lap("embed")
        if not queries:
            fused = self.ranked(question, vectors[0], scope, lap)
        else:
            bodies = [self.bodies(t, v, scope) for t, v in zip(texts, vectors, strict=True)]
            lists = [self._hits(keyword, body) for keyword, body, _ in bodies]
            lap("bm25")
            lists += [self._hits(self.vector, dense) for _, _, dense in bodies]
            lap("knn")
            fused = checked(fuse(lists)[:DEPTH], scope, self.chunks)
        heads = [with_header(self.chunks[i], self.heads) for i in fused[: self.depth]]
        order = reorder(fused, self.score(question, heads), self.depth)
        lap("rerank")
        ms["total"] = lap.total()
        return order, ms, getattr(self.score, "last_tokens", 0)

    def _hits(self, index: str, body: dict) -> list[str]:
        return [h["_id"] for h in self.client.search(index=index, body=body)["hits"]["hits"]]


class Stopwatch:
    """`lap(step)` records under `step` the ms since the previous lap, in `lap.ms`."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self.start = self.last = time.perf_counter()

    def __call__(self, step: str) -> None:
        now = time.perf_counter()
        self.ms[step] = (now - self.last) * 1000
        self.last = now

    def total(self) -> float:
        return (time.perf_counter() - self.start) * 1000


def checked(fused: list[str], scope: Scope | None, chunks: Mapping[str, Chunk]) -> list[str]:
    """The fused list; with a scope, after checking again that every chunk is permitted."""
    if scope is not None:
        scope.check(fused, {i: chunks[i].doc_id for i in fused})
    return fused


class AsyncRetriever:
    """Retriever.search without blocking, for the app: the same steps, settings and order.

    OpenSearch is called over its REST API and Voyage over httpx, both with async clients, so a
    request waiting on them holds no thread. `embed` and `rerank` can be swapped (fakes.py).
    Each call is a span when tracing is on (tracing.py); the sync Retriever, used by the
    evals, has none.
    """

    embed_model = rerank_model = ""  # model names for the spans, set in __init__

    def __init__(self, base: Retriever) -> None:
        import httpx

        self.chunks, self.heads = base.chunks, base.heads
        self.keyword, self.vector = base.keyword, base.vector
        self.encoder, self.scorer = base.encoder, base.score
        self.scope, self.bodies = base.scope, base.bodies  # permissions are shared with `base`
        self.depth = base.depth
        self.embed_model, self.rerank_model = load_config().embedding.model, MODEL
        self.rewriter = None  # fakes.py sets it to None: no recorded rewrite times to replay
        if base.rewrite:
            from enterprise_qa.rewrite import AsyncRewriter

            self.rewriter = AsyncRewriter()
        self.opensearch = httpx.AsyncClient(base_url=load_config().bm25.url, timeout=120)
        auth = {"Authorization": base.score.client.headers["Authorization"]}
        self.voyage = httpx.AsyncClient(headers=auth, timeout=60)

    async def embed(self, question: str):
        return await self.encoder.aencode_query(question, self.voyage)

    async def rerank(self, question: str, texts: Sequence[str]) -> list[float]:
        return await self.scorer.ascore(question, texts, self.voyage)

    async def _embedded(self, text: str):
        attrs = {"gen_ai.operation.name": "embeddings", "gen_ai.provider.name": "voyage",
                 "gen_ai.request.model": self.embed_model,
                 "langfuse.observation.type": "embedding"}  # fmt: skip
        with tracing.span(f"embeddings {self.embed_model}", tracing.CLIENT, **attrs) as s:
            vector = await self.embed(text)
            tracing.set_io(s, input=text)  # the question or a rewrite of it, with content "qa"
            tracing.set_summary(
                s, {"dimensions": len(vector) if hasattr(vector, "__len__") else None}
            )
            return vector

    async def _searched(self, text: str, scope: Scope | None) -> tuple[list[str], list[str]]:
        """BM25 and k-NN ids for one query, the two searches at once."""
        vector = await self._embedded(text)
        keyword, body, dense_body = self.bodies(text, vector, scope)
        bm25, dense = await asyncio.gather(
            self._ids(keyword, body), self._ids(self.vector, dense_body)
        )
        return bm25, dense

    async def _ids(self, index: str, body: dict) -> list[str]:
        attrs = {"db.system.name": "opensearch", "db.operation.name": "search",
                 "db.collection.name": index,
                 "qa.search": "knn" if index == self.vector else "bm25",
                 "langfuse.observation.type": "retriever"}  # fmt: skip
        with tracing.span(f"search {index}", tracing.CLIENT, **attrs) as s:
            response = await self.opensearch.post(f"/{index}/_search", json=body)
            response.raise_for_status()
            ids = [h["_id"] for h in response.json()["hits"]["hits"]]
            tracing.set_attrs(s, **{"db.response.returned_rows": len(ids)})
            tracing.set_summary(s, {"rows": len(ids), "top": ids[:5]},
                                {"search": attrs["qa.search"], "size": body.get("size"),
                                 "filtered": "filter" in json.dumps(body)})  # fmt: skip
            return ids

    async def _rewritten(self, question: str):
        settings = getattr(self.rewriter, "settings", None)
        model = str(getattr(settings, "model", "") or "")
        attrs = tracing.chat_attrs(model, "rewrite") if model else {}
        with tracing.span("qa.rewrite", **attrs) as s:
            queries, rewrite_ms, error = await self.rewriter(question)
            tracing.set_attrs(s, **{"qa.rewrite.queries": len(queries),
                                    "qa.rewrite.error": error or None})  # fmt: skip
            tracing.set_summary(s, None, tracing.with_question({"call": "rewrite"}, question))
            if tracing.content():
                tracing.set_io(s, output=queries)  # derived from the question, no chunk text
            else:
                tracing.set_summary(s, {"queries": len(queries)})
            return queries, rewrite_ms, error

    def _scoped(self, user: str | None) -> Scope | None:
        if user is None:
            return None
        with tracing.span("acl.scope") as s:
            scope = self.scope(user)
            tracing.set_attrs(s, **{"qa.acl.principals": len(scope.principals),
                                    "qa.acl.documents": len(scope.docs)})  # fmt: skip
            # counts only, at every level: principals would say who can see what
            counts = {"principals": len(scope.principals), "documents": len(scope.docs)}
            tracing.set_summary(s, counts, {"user_given": True})
            return scope

    async def search(
        self, question: str, user: str | None = None
    ) -> tuple[list[str], dict[str, float], int]:
        lap = Stopwatch()
        ms = lap.ms
        scope = self._scoped(user)
        if scope is not None:
            lap("acl")
        if self.rewriter is None:
            vector = await self._embedded(question)
            lap("embed")
            keyword, body, dense_body = self.bodies(question, vector, scope)
            bm25 = await self._ids(keyword, body)
            lap("bm25")
            dense = await self._ids(self.vector, dense_body)
            lap("knn")
            lists = [bm25, dense]
        else:
            # the question's own searches run while Haiku writes the extra queries
            own, (queries, rewrite_ms, _) = await asyncio.gather(
                self._searched(question, scope), self._rewritten(question)
            )
            ms["rewrite"] = rewrite_ms
            lap("question")
            more = await asyncio.gather(*(self._searched(q, scope) for q in queries))
            lap("queries")
            lists = [*own, *(lst for pair in more for lst in pair)]
        with tracing.span("qa.fuse", **{"qa.fuse.lists": len(lists),
                                         "qa.acl.checked": scope is not None}) as s:  # fmt: skip
            fused = checked(fuse(lists)[:DEPTH], scope, self.chunks)
            tracing.set_summary(s, {"chunks": len(fused), "top": fused[:10]},
                                {"lists": len(lists), "method": "rrf",
                                 "acl_checked": scope is not None})  # fmt: skip
        texts = [with_header(self.chunks[i], self.heads) for i in fused[: self.depth]]
        # A retriever, not a generation: with a model name and no type, Langfuse infers a
        # generation and shows its usage, cost and input as "undefined".
        attrs = {
            "gen_ai.operation.name": "rerank",
            "gen_ai.provider.name": "voyage",
            "gen_ai.request.model": self.rerank_model,
            "langfuse.observation.type": "retriever",
            "qa.rerank.documents": len(texts),
        }
        with tracing.span(f"rerank {self.rerank_model}", tracing.CLIENT, **attrs) as s:
            scores = await self.rerank(question, texts)
            order = reorder(fused, scores, self.depth)
            tokens = getattr(self.scorer, "last_tokens", 0)
            tracing.set_attrs(s, **{"qa.rerank.tokens": tokens})
            tracing.set_io(s, input=question)
            tracing.set_summary(s, {"documents": len(texts), "tokens": tokens,
                                    "top": order[:10]})  # fmt: skip
        lap("rerank")
        ms["total"] = lap.total()
        return order, ms, getattr(self.scorer, "last_tokens", 0)


def cache() -> Path:
    return load_config().paths.cache / "retrieve"


def split_all(split: str) -> list[Question]:
    """Every question of a split, with or without gold documents, in id order."""
    ids = set(load_split()[split])
    return [q for q in load_questions() if q.question_id in ids]


def stack_tag(rewrite: bool, depth: int) -> str:
    """'' for the stack before D34, so earlier runs keep their file names."""
    return ("-rewrite" if rewrite else "") + (f"-rerank{depth}" if depth != DEPTH_RERANK else "")


def run_file(split: str, corpus: str = "subset", tag: str = "") -> Path:
    name = f"full-{split}" if corpus == "full" else split
    return cache() / f"{name}{tag}.jsonl"


def load(split: str, corpus: str = "subset", tag: str = "") -> dict[str, Retrieved]:
    path = run_file(split, corpus, tag)
    if not path.exists():
        return {}
    rows = (Retrieved.model_validate_json(line) for line in path.read_text().splitlines())
    return {r.question_id: r for r in rows}


def run(split: str, corpus: str = "subset") -> None:
    """Every question of `split` with the configured stack, into that stack's own file."""
    settings = load_config().retrieval
    tag = stack_tag(settings.rewrite, settings.rerank_depth)
    questions = split_all(split)
    done = load(split, corpus, tag)
    todo = [q for q in questions if q.question_id not in done]
    if not todo:
        print(f"{split}: all {len(questions)} questions already retrieved")
        return
    retriever = Retriever(corpus)
    retriever.search(todo[0].question)  # warm-up, untimed
    path = run_file(split, corpus, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for i, q in enumerate(todo, start=1):
            ids, ms, tokens = retriever.search(q.question)
            queries, error = retriever.last_rewrite
            row = Retrieved(question_id=q.question_id, chunk_ids=ids, latency_ms=ms,
                            rerank_tokens=tokens, queries=queries, rewrite_error=error)  # fmt: skip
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
    commands.choices["run"].add_argument("--corpus", default="subset", choices=("subset", "full"))
    args = cli.parse_args()
    run(args.split, args.corpus) if args.command == "run" else check(args.split)


if __name__ == "__main__":
    main()
