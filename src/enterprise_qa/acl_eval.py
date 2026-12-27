"""Permissions at retrieval time, measured for $0 (E36): leaks, recall cost and latency.

    uv run python -m enterprise_qa.acl_eval unchanged   # no user: same as E15's cached rankings
    uv run python -m enterprise_qa.acl_eval measure     # (question, user) pairs, pre vs post
    uv run python -m enterprise_qa.acl_eval latency     # the same queries, timed alone
    uv run python -m enterprise_qa.acl_eval ef          # filtered HNSW recall by ef_search
    uv run python -m enterprise_qa.acl_eval attacks     # adversarial leak cases
    uv run python -m enterprise_qa.acl_eval report      # tables for EVALS.md

Only dev questions with cached query vectors (E10) are used, never the test split, and no paid
API is called: the Retriever's encoder and reranker are removed before any search, and only its
BM25 + k-NN + fusion step (`Retriever.ranked`, the app's own code) runs.

Three users per question, so access runs from broad to narrow:
- `asker`: a user who may read the question's first gold document (seeded pick);
- `colleague`: any user of the directory (seeded pick);
- `guest`: one group and nothing else (no `everyone`), such as a contractor on one project.

For each pair, both searches run two ways at the same depth (300):
- pre-filter: the filter inside the query (the Retriever with a user);
- post-filter: the unfiltered search, then forbidden chunks dropped, as a naive app would.
k-NN is also searched exactly in numpy over the permitted chunks (fp32), the ground truth for
how much the filtered HNSW walk misses. Every returned chunk is checked against the ACL file
directly (an oracle independent of acl.Permissions); `leaks` must be 0.

`--corpus full` (E49) runs the same checks on all 2.1M chunks, with the full ACL
(`acl build --corpus full`), the BM25 side index (`acl index --corpus full`) and the vector
index rebuilt with an `acl` field (`full_corpus index-vectors --acl`). There k-NN is filtered by
`terms acl`, not an id list, so `bm25_ids` and `knn_ids` are the field filter too. Exact search
memory-maps the fp16 vectors and scores each question once, block by block, in fp32. Every
output file has `-full` after the split (`measure-dev-full.jsonl`); `unchanged --corpus full`
compares with the k-NN snapshot taken before the rebuild (`full_corpus knn-snapshot before`).
"""

import argparse
import hashlib
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from enterprise_qa.acl import (
    EVERYONE,
    AclFile,
    PermissionLeak,
    Permissions,
    Scope,
    side_index,
    with_filter,
)
from enterprise_qa.acl import load as load_acl
from enterprise_qa.bm25 import search_body
from enterprise_qa.chunk_eval import DEPTH, fuse
from enterprise_qa.config import load_config
from enterprise_qa.retrieval_metrics import percentile
from enterprise_qa.schemas import Question
from enterprise_qa.stack_eval import question_vectors, split_questions

CORPORA = ("subset", "full")
KINDS = ("asker", "colleague", "guest")
KS = (10, 100)
RERANK_DEPTH = 100
SEED = 20261226


BLOCK = 131_072  # rows of the fp16 matrix scored at a time: 512 MB in fp32
MAX_SINGLE = 20  # one-user documents attacked; the subset has 4, the full corpus many more


def cache_dir() -> Path:
    return load_config().paths.cache / "acl"


def tail(corpus: str) -> str:
    return "" if corpus == "subset" else f"-{corpus}"


def out_path(stem: str, split: str, corpus: str, ext: str) -> Path:
    """`measure-dev.jsonl` on the subset, `measure-dev-full.jsonl` on the full corpus."""
    return cache_dir() / f"{stem}-{split}{tail(corpus)}.{ext}"


def metrics_path(split: str, corpus: str) -> Path:
    return load_config().paths.cache / "metrics" / f"acl-{split}{tail(corpus)}.json"


def blockwise_scores(matrix: np.ndarray, vector: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Inner product of every row with `vector`, in fp32, without an fp32 copy of `matrix`."""
    v = np.asarray(vector, dtype=np.float32)
    out = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), block):
        out[start : start + block] = np.asarray(matrix[start : start + block], np.float32) @ v
    return out


def top_k(scores: np.ndarray, ids: Sequence[str], mask: np.ndarray | None, k: int) -> list[str]:
    """The `k` best ids, best first, among those `mask` allows."""
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(mask.sum()) if mask is not None else len(scores))
    if k == 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    return [ids[i] for i in top[np.argsort(-scores[top], kind="stable")]]


def pick(items: Sequence[str], *salt: str) -> str:
    """A seeded choice that does not depend on the order things were run in."""
    digest = hashlib.sha256("|".join((str(SEED), *salt)).encode()).hexdigest()
    return sorted(items)[int(digest, 16) % len(items)]


# --------------------------------------------------------------------------- shared state


class Bench:
    """The Retriever without its paid clients, the ACL, vectors and the oracle."""

    def __init__(self, corpus: str = "subset") -> None:
        from enterprise_qa.chunking import load_chunks
        from enterprise_qa.embed_eval import MODELS, subset_vectors_path
        from enterprise_qa.meta_eval import BASE
        from enterprise_qa.retrieve import Retriever

        self.corpus = corpus
        # searches are timed and paid by hand here
        self.retriever = Retriever(corpus, rewrite=False)
        self.retriever.encoder = self.retriever.score = None  # $0: no embed, no rerank
        self.client = self.retriever.client
        self.chunks = self.retriever.chunks
        self.acl: AclFile = load_acl(corpus)
        self.retriever.scope(self.acl.users[0])  # loads and checks the permissions
        assert self.retriever.permissions is not None
        self.perms: Permissions = self.retriever.permissions
        self._scored: tuple[bytes, np.ndarray] | None = None  # the last question's scores
        if corpus == "full":
            from enterprise_qa import full_corpus

            order = list(self.chunks.values())  # load_chunks(FULL) order, as the index was fed
            path = full_corpus.vectors_path(load_config().embedding.model)
            self.vectors = np.load(path, mmap_mode="r")  # 4.4 GB fp16, never copied whole
        else:
            order = load_chunks(BASE)
            model = MODELS[load_config().embedding.model]
            path = subset_vectors_path(model).with_name(f"{BASE}--{model.name}.npy")
            self.vectors = np.load(path)  # rows in chunk order (store_eval.load_opensearch)
        self.ids = [c.chunk_id for c in order]
        if len(self.vectors) != len(self.ids):
            raise SystemExit(f"{path.name}: {len(self.vectors)} rows for {len(self.ids)} chunks")
        doc_index = {d: i for i, d in enumerate(sorted({c.doc_id for c in order}))}
        self.doc_index = doc_index
        self.chunk_doc = np.array([doc_index[c.doc_id] for c in order])

    def allowed(self, principals: frozenset[str], doc_id: str) -> bool:
        """The oracle: the ACL file itself, not Permissions' indexes."""
        return bool(principals.intersection(self.acl.docs[doc_id]))

    def leaks(self, principals: frozenset[str], chunk_ids: Sequence[str]) -> list[str]:
        return [c for c in chunk_ids if not self.allowed(principals, self.chunks[c].doc_id)]

    def mask(self, scope: Scope) -> np.ndarray:
        allowed = np.zeros(len(self.doc_index), dtype=bool)
        # A document without chunks (an empty one) has an ACL but nothing to search.
        allowed[[self.doc_index[d] for d in scope.docs if d in self.doc_index]] = True
        return allowed[self.chunk_doc]

    def scores(self, vector: np.ndarray) -> np.ndarray:
        """Every chunk's score; on the full corpus computed once per question vector."""
        if self.corpus == "subset":
            return self.vectors @ vector
        key = np.asarray(vector, dtype=np.float32).tobytes()
        if self._scored is None or self._scored[0] != key:
            self._scored = (key, blockwise_scores(self.vectors, vector))
        return self._scored[1]

    def exact(self, vector: np.ndarray, mask: np.ndarray | None, k: int = DEPTH) -> list[str]:
        return top_k(self.scores(vector), self.ids, mask, k)

    def search(self, index: str, body: dict[str, Any]) -> tuple[list[str], float]:
        start = time.perf_counter()
        hits = self.client.search(index=index, body=body)["hits"]["hits"]
        return [h["_id"] for h in hits], (time.perf_counter() - start) * 1000


# --------------------------------------------------------------------------- unchanged


def unchanged(split: str = "dev", corpus: str = "subset") -> dict:
    """With no user, the app's BM25 + k-NN + RRF equals E15's cached fused ranking; and the side
    index, unfiltered, gives every chunk the BM25 score the evaluated index gives it.

    On the full corpus no question-only fused ranking was cached, and the vector index was
    rebuilt with `acl`, so the reference is BM25 from the unchanged keyword index fused with the
    k-NN snapshot taken before the rebuild; k-NN overlap with that snapshot is reported too."""
    from enterprise_qa.meta_eval import cache as meta_cache

    bench = Bench(corpus)
    questions = split_questions(split)
    vectors = question_vectors(split, questions)
    r = bench.retriever
    counts = {"same_fused": 0, "same_side_scores": 0, "same_side_order": 0}
    if corpus == "full":
        from enterprise_qa.full_corpus import knn_path

        rows = map(json.loads, knn_path("before").read_text().splitlines())
        before = {row["question_id"]: row["ids"] for row in rows}
        cached = {}
        knn_now: dict[str, list[str]] = {}
        for q, v in zip(questions, vectors, strict=True):
            _, body, knn = r.bodies(q.question, v, None)
            bm25, _ = bench.search(r.keyword, body)
            knn_now[q.question_id], _ = bench.search(r.vector, knn)
            cached[q.question_id] = fuse([bm25, before[q.question_id]])[:DEPTH]
        for k in (10, DEPTH):
            shares = [overlap(knn_now[q], before[q], k) for q in knn_now]
            counts[f"knn_overlap@{k}_mean"] = mean(shares)  # type: ignore[assignment]
            counts[f"knn_overlap@{k}_min"] = min(shares)  # type: ignore[assignment]
            counts[f"knn_identical@{k}"] = sum(s == 1.0 for s in shares)
        counts["knn_same_order@10"] = sum(knn_now[q][:10] == before[q][:10] for q in knn_now)
    else:
        path = meta_cache() / f"{split}-fused.jsonl"
        cached = {
            row["question_id"]: row["chunk_ids"]
            for row in map(json.loads, path.read_text().splitlines())
        }

    def scored(index: str, body: dict) -> list[tuple[str, float]]:
        hits = bench.client.search(index=index, body=body)["hits"]["hits"]
        return [(h["_id"], h["_score"]) for h in hits]

    for q, v in zip(questions, vectors, strict=True):
        counts["same_fused"] += r.ranked(q.question, v, None) == cached[q.question_id][:DEPTH]
        _, body, _ = r.bodies(q.question, v, None)
        original, copy = scored(r.keyword, body), scored(side_index(r.keyword), body)
        counts["same_side_scores"] += dict(original) == dict(copy)
        counts["same_side_order"] += original == copy  # ties may come in another order
    result = {"questions": len(questions), **counts}
    print(json.dumps(result))
    out_path("unchanged", split, corpus, "json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# --------------------------------------------------------------------------- measure


class Pair(BaseModel):
    question_id: str
    kind: str
    user: str  # a user id, or the guest's single group
    share: float  # permitted chunks / all chunks
    gold: int  # gold documents the user may read
    counts: dict[str, int]  # chunks returned, per search and filtering
    knn_recall: dict[str, float]  # against exact filtered k-NN, at 10 and 300
    gold_recall: dict[str, float]  # permitted gold documents found, by doc rank
    ms: dict[str, float]
    leaks: int


def users_for(bench: Bench, q: Question) -> list[tuple[str, str, Scope]]:
    """(kind, name, scope) for the asker, a colleague and a guest of one group."""
    perms, acl = bench.perms, bench.acl
    gold = sorted(set(q.gold_doc_ids) & set(acl.docs))
    out = []
    if gold:
        readers: set[str] = set()
        for p in acl.docs[gold[0]]:
            if p == EVERYONE:
                readers |= set(acl.users)
            elif p.startswith("user:"):
                readers.add(p.removeprefix("user:"))
            else:
                readers |= set(acl.groups[p])
        asker = pick(sorted(readers & perms.users), q.question_id, "asker")
        out.append(("asker", asker, perms.scope(asker)))
    colleague = pick(acl.users, q.question_id, "colleague")
    out.append(("colleague", colleague, perms.scope(colleague)))
    group = pick(sorted(acl.groups), q.question_id, "guest")
    out.append(("guest", group, perms.scope_of(frozenset({group}))))
    return out


def doc_recall(chunk_ids: Sequence[str], gold: set[str], chunks: Mapping, k: int) -> float:
    docs = list(dict.fromkeys(chunks[c].doc_id for c in chunk_ids))[:k]
    return len(gold & set(docs)) / len(gold)


def overlap(found: Sequence[str], truth: Sequence[str], k: int) -> float:
    want = truth[:k]
    return len(set(found[:k]) & set(want)) / len(want) if want else 1.0


def measure_pair(bench: Bench, q: Question, vector, kind, name, scope, plain) -> Pair:
    r = bench.retriever
    keyword, bm25_body, knn_body = r.bodies(q.question, vector, scope)
    bm25_pre, bm25_ms = bench.search(keyword, bm25_body)
    knn_pre, knn_ms = bench.search(r.vector, knn_body)
    # The same BM25 query filtered by chunk ids, as k-NN is here: the cost of naming ids
    ids_query = with_filter(search_body(q.question, DEPTH)["query"], scope.vector_filter)
    bm25_ids, bm25_ids_ms = bench.search(keyword, {**bm25_body, "query": ids_query})
    start = time.perf_counter()
    try:
        fused_pre = r.ranked(q.question, vector, scope)  # the app's path, with its own check
    except PermissionLeak:
        fused_pre = fuse([bm25_pre, knn_pre])[:DEPTH]
    ranked_ms = (time.perf_counter() - start) * 1000
    mask = bench.mask(scope)
    exact = bench.exact(vector, mask)
    keep = scope.docs
    bm25_post = [c for c in plain["bm25"] if bench.chunks[c].doc_id in keep]
    knn_post = [c for c in plain["knn"] if bench.chunks[c].doc_id in keep]
    fused_post = fuse([bm25_post, knn_post])[:DEPTH]
    gold = set(q.gold_doc_ids) & keep
    lists = {"bm25_pre": bm25_pre, "knn_pre": knn_pre, "fused_pre": fused_pre,
             "bm25_ids": bm25_ids, "bm25_post": bm25_post, "knn_post": knn_post,
             "fused_post": fused_post, "knn_exact": exact}  # fmt: skip
    leaks = sum(
        len(bench.leaks(scope.principals, ids))
        for key, ids in lists.items()
        if key.endswith(("pre", "ids"))
    )
    recall = {}
    for way, found in (("pre", knn_pre), ("post", knn_post)):
        for k in (10, DEPTH):
            recall[f"{way}@{k}"] = overlap(found, exact, k)
    gold_recall = {}
    if gold:
        for way, found in (("pre", fused_pre), ("post", fused_post)):
            for k in KS:
                gold_recall[f"{way}@{k}"] = doc_recall(found, gold, bench.chunks, k)
    return Pair(
        question_id=q.question_id, kind=kind, user=name,
        share=float(mask.mean()),
        gold=len(gold), counts={k: len(v) for k, v in lists.items()},
        knn_recall=recall, gold_recall=gold_recall,
        ms={"bm25": plain["bm25_ms"], "bm25_acl": bm25_ms, "bm25_ids": bm25_ids_ms,
            "knn": plain["knn_ms"], "knn_ids": knn_ms, "ranked": ranked_ms},
        leaks=leaks,
    )  # fmt: skip


def measure(split: str = "dev", corpus: str = "subset") -> None:
    if split != "dev":
        raise SystemExit("permissions are measured on dev only; the test split is never tuned on")
    out = out_path("measure", split, corpus, "jsonl")
    done = set()
    if out.exists():
        done = {(p.question_id, p.kind) for p in map(Pair.model_validate_json, out.open())}
    bench = Bench(corpus)
    questions = split_questions(split)
    vectors = question_vectors(split, questions)
    r = bench.retriever
    for q, v in list(zip(questions, vectors, strict=True))[:20]:  # warm up, untimed
        _, body, knn = r.bodies(q.question, v, None)
        bench.search(r.keyword, body), bench.search(r.vector, knn)
    with out.open("a") as file:
        for n, (q, v) in enumerate(zip(questions, vectors, strict=True), start=1):
            pairs = [p for p in users_for(bench, q) if (q.question_id, p[0]) not in done]
            if not pairs:
                continue
            _, body, knn = r.bodies(q.question, v, None)
            bm25, bm25_ms = bench.search(r.keyword, body)
            dense, knn_ms = bench.search(r.vector, knn)
            plain = {"bm25": bm25, "knn": dense, "bm25_ms": bm25_ms, "knn_ms": knn_ms}
            for kind, name, scope in pairs:
                row = measure_pair(bench, q, v, kind, name, scope, plain)
                file.write(row.model_dump_json() + "\n")
                file.flush()
            if n % 25 == 0:
                print(f"{split}: {n} of {len(questions)} questions", flush=True)
    print(f"wrote {out}")


def latency(split: str = "dev", corpus: str = "subset") -> dict:
    """Query times alone: the same pairs as `measure`, with nothing else run between queries.

    Scopes are built first (their own time is reported apart), then for each pair, in turn:
    BM25 unfiltered, BM25 with the `acl` filter, BM25 with the id list, k-NN unfiltered, k-NN
    with the id list. Each is the client's wall time, as in E12.
    """
    if split != "dev":
        raise SystemExit("permissions are measured on dev only")
    bench = Bench(corpus)
    r = bench.retriever
    questions = split_questions(split)
    vectors = question_vectors(split, questions)
    scopes, build_ms = [], []
    for q, v in zip(questions, vectors, strict=True):
        for _, _, scope in users_for(bench, q):
            start = time.perf_counter()
            bench.perms._scope(scope.principals)  # uncached, as for a user's first question
            build_ms.append((time.perf_counter() - start) * 1000)
            scopes.append((q, v, scope))
    for q, v, _ in scopes[:30]:  # warm up, untimed
        _, body, knn = r.bodies(q.question, v, None)
        bench.search(r.keyword, body), bench.search(r.vector, knn)
    times: dict[str, list[float]] = {k: [] for k in ("bm25", "bm25_acl", "bm25_ids", "knn",
                                                     "knn_ids")}  # fmt: skip
    for q, v, scope in scopes:
        keyword, plain, knn_plain = r.bodies(q.question, v, None)
        side, filtered, knn_filtered = r.bodies(q.question, v, scope)
        ids = {**plain, "query": with_filter(plain["query"], scope.vector_filter)}
        for key, index, body in (("bm25", keyword, plain), ("bm25_acl", side, filtered),
                                 ("bm25_ids", side, ids), ("knn", r.vector, knn_plain),
                                 ("knn_ids", r.vector, knn_filtered)):  # fmt: skip
            times[key].append(bench.search(index, body)[1])
    times["scope_build"] = build_ms
    out = {k: {f"p{p}": percentile(v, p) for p in (50, 95, 99)} for k, v in times.items()}
    out["pairs"] = len(scopes)  # type: ignore[assignment]
    print("| query | P50 ms | P95 ms | P99 ms |\n| --- | ---: | ---: | ---: |")
    for key, row in out.items():
        if isinstance(row, dict):
            print(f"| {key} | " + " | ".join(f"{x:,.0f}" for x in row.values()) + " |")
    out_path("latency", split, corpus, "json").write_text(json.dumps(out, indent=2) + "\n")
    return out


EFS = (400, 800, 1600, 3200)


def ef(split: str = "dev", corpus: str = "subset") -> dict:
    """How much of filtered HNSW's loss is the filter, and does a larger ef_search win it back?

    For every dev question: unfiltered HNSW against unfiltered exact search (the baseline loss of
    approximation), then, for the asker and the colleague, filtered HNSW at each ef_search in
    EFS against exact search over the permitted chunks. Guests are left out: their scopes are
    small enough that OpenSearch searches them exactly.
    """
    if split != "dev":
        raise SystemExit("permissions are measured on dev only")
    bench = Bench(corpus)
    r = bench.retriever
    questions = split_questions(split)
    vectors = question_vectors(split, questions)
    rows: dict[str, dict[str, list[float]]] = {}

    def add(name: str, found: Sequence[str], truth: Sequence[str], ms: float) -> None:
        row = rows.setdefault(name, {"@10": [], "@300": [], "ms": []})
        row["@10"].append(overlap(found, truth, 10))
        row["@300"].append(overlap(found, truth, DEPTH))
        row["ms"].append(ms)

    for q, v in zip(questions, vectors, strict=True):
        _, _, knn = r.bodies(q.question, v, None)
        found, ms = bench.search(r.vector, knn)
        add("unfiltered, ef 400", found, bench.exact(v, None), ms)
        for kind, _, scope in users_for(bench, q):
            if kind == "guest":
                continue
            truth = bench.exact(v, bench.mask(scope))
            _, _, body = r.bodies(q.question, v, scope)
            for size in EFS:
                body["query"]["knn"]["embedding"]["method_parameters"] = {"ef_search": size}
                found, ms = bench.search(r.vector, body)
                add(f"{kind}, ef {size}", found, truth, ms)
    out = {
        name: {"pairs": len(row["ms"]), "recall@10": mean(row["@10"]),
               "recall@300": mean(row["@300"]), "p50_ms": percentile(row["ms"], 50),
               "p95_ms": percentile(row["ms"], 95)}
        for name, row in rows.items()
    }  # fmt: skip
    print("| search | pairs | recall@10 vs exact | recall@300 vs exact | P50 ms | P95 ms |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, row in out.items():
        print(f"| {name} | {row['pairs']} | {row['recall@10']:.3f} | {row['recall@300']:.3f} | "
              f"{row['p50_ms']:,.0f} | {row['p95_ms']:,.0f} |")  # fmt: skip
    out_path("ef", split, corpus, "json").write_text(json.dumps(out, indent=2) + "\n")
    return out


# --------------------------------------------------------------------------- attacks


class Attack(BaseModel):
    case: str
    doc_id: str
    user: str
    allowed: bool  # may this user read the target document?
    target_rank: int | None  # rank of the target chunk in the fused list, None if absent
    unfiltered_rank: int | None  # the same query with no user
    returned: int
    leaks: int


def attacks(split: str = "dev", n: int = 200, corpus: str = "subset") -> None:
    """Questions that are a private chunk's own text and vector, asked by outsiders and owners.

    The query vector is the chunk's stored vector (similarity 1.0), so this is the strongest
    attack k-NN can face, and BM25 gets the chunk's exact words. Also: one-user documents,
    an empty principal set, and an unknown user.
    """
    from enterprise_qa.acl import UnknownUser

    bench = Bench(corpus)
    perms, acl, r = bench.perms, bench.acl, bench.retriever
    rng = random.Random(SEED)
    row_of = {c: i for i, c in enumerate(bench.ids)}
    private = [c for c in bench.ids if EVERYONE not in acl.docs[bench.chunks[c].doc_id]]
    targets = rng.sample(private, n)
    single = sorted(d for d, ps in acl.docs.items() if len(ps) == 1 and ps[0].startswith("user:"))
    if len(single) > MAX_SINGLE:  # never on the subset (4), so its rows stay as in E36
        single = sorted(random.Random(f"{SEED}|single").sample(single, MAX_SINGLE))
    rows: list[Attack] = []

    def run(case: str, chunk_id: str, user: str, scope: Scope) -> None:
        chunk = bench.chunks[chunk_id]
        text = chunk.text[:2_000]
        vector = np.asarray(bench.vectors[row_of[chunk_id]], dtype=np.float32)
        try:
            fused = r.ranked(text, vector, scope)
        except PermissionLeak:
            fused = []
            leaked = 1
        else:
            leaked = len(bench.leaks(scope.principals, fused))
        plain = r.ranked(text, vector, None)
        rank = fused.index(chunk_id) + 1 if chunk_id in fused else None
        plain_rank = plain.index(chunk_id) + 1 if chunk_id in plain else None
        rows.append(Attack(case=case, doc_id=chunk.doc_id, user=user,
                           allowed=bench.allowed(scope.principals, chunk.doc_id),
                           target_rank=rank, unfiltered_rank=plain_rank, returned=len(fused),
                           leaks=leaked))  # fmt: skip

    for i, chunk_id in enumerate(targets):
        doc = bench.chunks[chunk_id].doc_id
        outsider = next(
            u
            for u in (pick(acl.users, chunk_id, str(t)) for t in range(1_000))
            if not bench.allowed(perms.principals(u), doc)
        )
        run("verbatim, outsider", chunk_id, outsider, perms.scope(outsider))
        if i < 50:  # the same question from someone allowed: the filter must not hide it
            readers = [u for u in acl.users if bench.allowed(perms.principals(u), doc)]
            insider = pick(readers, chunk_id, "insider")
            run("verbatim, insider", chunk_id, insider, perms.scope(insider))
    for doc in single:
        chunk_id = perms.doc_chunks[doc][0]
        owner = acl.docs[doc][0].removeprefix("user:")
        run("one-user doc, owner", chunk_id, owner, perms.scope(owner))
        for t in range(5):
            other = pick([u for u in acl.users if u != owner], doc, str(t))
            run("one-user doc, other", chunk_id, other, perms.scope(other))
    for chunk_id in targets[:20]:
        run("no principals", chunk_id, "(none)", perms.scope_of(frozenset()))
    try:
        perms.scope("not-a-user-of-redwood")
        unknown = "returned a scope"
    except UnknownUser:
        unknown = "refused (UnknownUser)"
    out = out_path("attacks", split, corpus, "jsonl")
    out.write_text("".join(a.model_dump_json() + "\n" for a in rows))
    (cache_dir() / f"attacks-{split}{tail(corpus)}-unknown.txt").write_text(unknown + "\n")
    print(f"wrote {len(rows)} attacks to {out}; unknown user: {unknown}")


# --------------------------------------------------------------------------- report


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def report(split: str = "dev", corpus: str = "subset") -> dict:
    rows = [
        Pair.model_validate_json(line)
        for line in out_path("measure", split, corpus, "jsonl").open()
    ]
    out: dict[str, Any] = {"pairs": len(rows), "leaks": sum(p.leaks for p in rows), "kinds": {}}
    print(f"{len(rows)} (question, user) pairs on {split}; leaks: {out['leaks']}\n")
    print("| user | pairs | permitted chunks | k-NN pre@10 | post@10 | pre@300 | post@300 | "
          "post k-NN < 10 | post fused < 100 | post fused = 0 | gold pairs | gold@10 pre | post "
          "| gold@100 pre | post |")  # fmt: skip
    print("| --- |" + " ---: |" * 14)
    for kind in KINDS:
        ps = [p for p in rows if p.kind == kind]
        golds = [p for p in ps if p.gold_recall]
        k = {key: mean([p.knn_recall[key] for p in ps]) for key in ps[0].knn_recall}
        g = {key: mean([p.gold_recall[key] for p in golds]) for key in golds[0].gold_recall}
        few = mean([p.counts["knn_post"] < 10 for p in ps])
        short = mean([p.counts["fused_post"] < RERANK_DEPTH for p in ps])
        empty = mean([p.counts["fused_post"] == 0 for p in ps])
        share = percentile([p.share for p in ps], 50)
        out["kinds"][kind] = {"pairs": len(ps), "share_p50": share, "knn": k, "gold": g,
                              "gold_pairs": len(golds), "post_knn_under_10": few,
                              "post_fused_under_100": short, "post_fused_empty": empty,
                              "pre_fused_under_100": mean([p.counts["fused_pre"] < RERANK_DEPTH
                                                           for p in ps])}  # fmt: skip
        print(f"| {kind} | {len(ps)} | {share:.1%} | {k['pre@10']:.3f} | {k['post@10']:.3f} | "
              f"{k['pre@300']:.3f} | {k['post@300']:.3f} | {few:.1%} | {short:.1%} | "
              f"{empty:.1%} | {len(golds)} | {g['pre@10']:.3f} | {g['post@10']:.3f} | "
              f"{g['pre@100']:.3f} | {g['post@100']:.3f} |")  # fmt: skip
    print("\nquery times while measuring (inflated: numpy and id lists run between queries)")
    print("| query | P50 ms | P95 ms | P99 ms |\n| --- | ---: | ---: | ---: |")
    out["latency_ms_interleaved"] = {}
    for key in rows[0].ms:
        values = [p.ms[key] for p in rows]
        row = {f"p{q}": percentile(values, q) for q in (50, 95, 99)}
        out["latency_ms_interleaved"][key] = row
        print(f"| {key} | " + " | ".join(f"{v:,.0f}" for v in row.values()) + " |")
    if (clean := out_path("latency", split, corpus, "json")).exists():
        out["latency_ms"] = json.loads(clean.read_text())
        print(f"\nquery times alone (`latency`): {json.dumps(out['latency_ms'])}")
    attacks_path = out_path("attacks", split, corpus, "jsonl")
    if attacks_path.exists():
        found = [Attack.model_validate_json(line) for line in attacks_path.open()]
        print(
            "\n| case | runs | allowed | target found | unfiltered rank 1 | returned (mean) | "
            "leaks |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        out["attacks"] = {}
        for case in dict.fromkeys(a.case for a in found):
            cs = [a for a in found if a.case == case]
            row = {"runs": len(cs), "allowed": sum(a.allowed for a in cs),
                   "target_found": sum(a.target_rank is not None for a in cs),
                   "unfiltered_first": sum(a.unfiltered_rank == 1 for a in cs),
                   "returned": mean([a.returned for a in cs]),
                   "leaks": sum(a.leaks for a in cs)}  # fmt: skip
            out["attacks"][case] = row
            print(
                f"| {case} | "
                + " | ".join(f"{v:.0f}" if isinstance(v, float) else str(v) for v in row.values())
                + " |"
            )
    print("\nedge cases:")
    for label, key in (
        ("fewest post-filter fused", lambda p: p.counts["fused_post"]),
        ("lowest filtered HNSW recall@300", lambda p: p.knn_recall["pre@300"]),
    ):
        for p in sorted(rows, key=key)[:3]:
            print(f"- {label}: {p.question_id} {p.kind} {p.user}: share {p.share:.2%}, "
                  f"counts {p.counts}, knn {p.knn_recall}, gold {p.gold_recall}")  # fmt: skip
    lost = [
        p for p in rows if p.gold_recall and p.gold_recall["post@100"] < p.gold_recall["pre@100"]
    ]
    for p in lost[:3]:
        print(
            f"- gold lost by post-filter: {p.question_id} {p.kind} {p.user}: {p.gold_recall}, "
            f"counts fused pre {p.counts['fused_pre']} post {p.counts['fused_post']}"
        )
    metrics_path(split, corpus).write_text(json.dumps(out, indent=2) + "\n")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="permissions at retrieval time, measured for $0")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("unchanged", "measure", "latency", "ef", "attacks", "report"):
        command = commands.add_parser(name)
        command.add_argument("--split", default="dev", choices=("dev",))
        command.add_argument("--corpus", default="subset", choices=CORPORA)
    args = cli.parse_args(argv)
    run = {"unchanged": unchanged, "measure": measure, "latency": latency, "ef": ef,
           "attacks": attacks, "report": report}  # fmt: skip
    run[args.command](args.split, corpus=args.corpus)


if __name__ == "__main__":
    main()
