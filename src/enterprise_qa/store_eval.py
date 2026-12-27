"""Gate D: OpenSearch k-NN against pgvector, both HNSW, on the 50K subset's voyage-4-lite vectors.

Each store is loaded with the same 207,927 vectors and the same graph settings, in full
precision and in 16-bit floats. Every dev question is then searched at several ef_search values,
with and without a filter on the source of its first gold document. Exact search with numpy is
the reference that approximate search is measured against.

    uv run python -m enterprise_qa.store_eval load opensearch|pgvector
    uv run python -m enterprise_qa.store_eval search
    uv run python -m enterprise_qa.store_eval report

Loading and searching cache their results, so each step reruns only what is missing.
"""

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import duckdb
import numpy as np

from enterprise_qa.chunk_eval import (
    DEPTH,
    Ranking,
    dev_questions,
    fuse,
    load_rankings,
    save,
    score_ranking,
)
from enterprise_qa.chunking import Chunk, load_chunks
from enterprise_qa.config import load_config
from enterprise_qa.dense import top_k
from enterprise_qa.embed_eval import (
    MODELS,
    SUBSET_STRATEGY,
    embedder,
    encode_queries,
    subset_vectors_path,
)
from enterprise_qa.retrieval_metrics import percentile
from enterprise_qa.schemas import Question

K = 100  # vectors returned per question; fused with BM25's 300
M = 16
EF_CONSTRUCTION = 128
EF_SEARCH = (100, 200, 400)
PRECISIONS = ("fp32", "fp16")
STORES = ("opensearch", "pgvector")
WARM_UP = 20


def cache() -> Path:
    return load_config().paths.cache / "stores"


def subset_vectors() -> tuple[list[Chunk], np.ndarray]:
    chunks = load_chunks(SUBSET_STRATEGY)
    vectors = np.load(subset_vectors_path(MODELS[load_config().embedding.model]))
    if len(vectors) != len(chunks):
        raise SystemExit(f"{len(vectors):,} vectors for {len(chunks):,} chunks")
    return chunks, vectors


def chunk_sources(chunks: Sequence[Chunk]) -> list[str]:
    """The source type (slack, jira, ...) of each chunk's document."""
    rows = duckdb.execute(
        "select distinct doc_id, source_type from read_parquet(?)",
        [str(load_config().paths.documents)],
    ).fetchall()
    source = dict(rows)
    return [source[c.doc_id] for c in chunks]


def query_vectors(questions: Sequence[Question]) -> np.ndarray:
    """The dev questions embedded once and cached, so every store gets the same vectors."""
    name = load_config().embedding.model
    path = load_config().paths.cache / "vectors" / f"dev-questions--{name}.npy"
    if path.exists():
        return np.load(path)
    from dotenv import load_dotenv

    from enterprise_qa.config import ROOT

    load_dotenv(ROOT / ".env")
    model = MODELS[name]
    vectors = encode_queries(model, embedder(model), [q.question for q in questions])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def question_sources(questions: Sequence[Question], chunks, sources) -> list[str]:
    """The filter for each question: the source of its first gold document."""
    by_doc = {c.doc_id: s for c, s in zip(chunks, sources, strict=True)}
    return [by_doc[q.gold_doc_ids[0]] for q in questions]


# ---------------------------------------------------------------- OpenSearch


def opensearch_index(precision: str, strategy: str = SUBSET_STRATEGY) -> str:
    return f"vectors-{strategy}-{precision}"


def opensearch_body(precision: str) -> dict:
    parameters: dict = {"m": M, "ef_construction": EF_CONSTRUCTION}
    if precision == "fp16":
        parameters["encoder"] = {"name": "sq", "parameters": {"bits": 16, "type": "fp16"}}
    return {
        "settings": {
            "index": {
                "knn": True,
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "-1",  # no refreshes while loading
            }
        },
        "mappings": {
            "properties": {
                "source": {"type": "keyword"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": 1024,
                    "method": {
                        "name": "hnsw",
                        "engine": "faiss",
                        "space_type": "innerproduct",
                        "parameters": parameters,
                    },
                },
            }
        },
    }


def load_opensearch(
    chunks,
    sources,
    vectors,
    strategy: str = SUBSET_STRATEGY,
    precisions=PRECISIONS,
    acl=None,
) -> dict:
    """Load vectors into a fresh HNSW index per precision. With `acl` (an acl.AclFile), every
    chunk also carries its document's principals in an `acl` keyword field, and the mapping
    records the ACL version (D33: filtered k-NN by field, not by an id list)."""
    from opensearchpy.helpers import streaming_bulk

    from enterprise_qa.bm25 import connect

    client = connect()
    out = {}
    for precision in precisions:
        index = opensearch_index(precision, strategy)
        client.indices.delete(index=index, ignore_unavailable=True)
        body = opensearch_body(precision)
        if acl is not None:
            body["mappings"]["properties"]["acl"] = {"type": "keyword"}
            body["mappings"]["_meta"] = {"acl_version": acl.version}
        client.indices.create(index=index, body=body)
        start = time.perf_counter()
        actions = (
            {
                "_index": index,
                "_id": c.chunk_id,
                "_source": {"source": s, "embedding": v.tolist()}
                | ({"acl": acl.docs[c.doc_id]} if acl is not None else {}),
            }
            for c, s, v in zip(chunks, sources, vectors, strict=True)
        )
        for _ in streaming_bulk(client, actions, chunk_size=500, request_timeout=600):
            pass  # raises on any failure
        client.indices.put_settings(index=index, body={"index": {"refresh_interval": "1s"}})
        client.indices.refresh(index=index, request_timeout=3600)
        loaded = time.perf_counter() - start
        # Each segment holds its own graph; one segment means one graph per search.
        client.indices.forcemerge(index=index, max_num_segments=1, request_timeout=7200)
        merged = time.perf_counter() - start - loaded
        if (count := client.count(index=index)["count"]) != len(chunks):
            raise SystemExit(f"{index} holds {count:,} vectors, expected {len(chunks):,}")
        client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{index}")
        in_cache: dict = {}
        for _ in range(60):  # the graph can reach the stats a little after warm-up returns
            stats = client.transport.perform_request("GET", "/_plugins/_knn/stats")
            if in_cache := next(iter(stats["nodes"].values()))["indices_in_cache"].get(index, {}):
                break
            time.sleep(1)
        store = client.indices.stats(index=index)["indices"][index]["primaries"]["store"]
        out[precision] = {
            "load_s": loaded, "index_s": merged,
            "graph_mb": in_cache.get("graph_memory_usage", 0) / 1024,
            "disk_mb": store["size_in_bytes"] / 2**20,
        }  # fmt: skip
        print(f"opensearch {precision}: {out[precision]}", flush=True)
    return out


def opensearch_searcher(precision: str, ef: int, filtered: bool) -> Callable:
    from enterprise_qa.bm25 import connect

    client, index = connect(), opensearch_index(precision)
    client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{index}")  # graph into memory

    def search(query: np.ndarray, source: str) -> list[str]:
        knn: dict = {"vector": query.tolist(), "k": K, "method_parameters": {"ef_search": ef}}
        if filtered:
            knn["filter"] = {"term": {"source": source}}
        body = {"size": K, "_source": False, "query": {"knn": {"embedding": knn}}}
        return [hit["_id"] for hit in client.search(index=index, body=body)["hits"]["hits"]]

    return search


# ---------------------------------------------------------------- pgvector


def pg_connect():
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(load_config().postgres.url, autocommit=True)
    conn.execute("create extension if not exists vector")
    register_vector(conn)
    return conn


PG_ORDER = {
    "fp32": "embedding <#> %s",
    "fp16": "embedding::halfvec(1024) <#> %s::halfvec(1024)",
}
PG_INDEX = {
    "fp32": "(embedding vector_ip_ops)",
    "fp16": "((embedding::halfvec(1024)) halfvec_ip_ops)",
}


def load_pgvector(chunks, sources, vectors) -> dict:
    from pgvector import Vector

    conn = pg_connect()
    conn.execute("drop table if exists chunks")
    conn.execute(
        "create table chunks (row int primary key, chunk_id text not null, "
        "source text not null, embedding vector(1024) not null)"
    )
    start = time.perf_counter()
    with conn.cursor() as cur:
        copy_sql = "copy chunks (row, chunk_id, source, embedding) from stdin with (format binary)"
        with cur.copy(copy_sql) as copy:
            copy.set_types(["int4", "text", "text", "vector"])
            for row, (c, s, v) in enumerate(zip(chunks, sources, vectors, strict=True)):
                copy.write_row([row, c.chunk_id, s, Vector(v)])
    conn.execute("vacuum analyze chunks")
    loaded = time.perf_counter() - start
    conn.execute("set maintenance_work_mem = '1536MB'")  # the graph fits, so the build is fast
    conn.execute("set max_parallel_maintenance_workers = 7")
    out = {}
    for precision in PRECISIONS:
        name = f"chunks_hnsw_{precision}"
        start = time.perf_counter()
        conn.execute(
            f"create index {name} on chunks using hnsw {PG_INDEX[precision]} "
            f"with (m = {M}, ef_construction = {EF_CONSTRUCTION})"
        )
        built = time.perf_counter() - start
        conn.execute("create extension if not exists pg_prewarm")
        conn.execute("select pg_prewarm(%s)", [name])  # into memory, as OpenSearch's warm-up
        size = conn.execute("select pg_relation_size(%s)", [name]).fetchone()[0]
        table = conn.execute("select pg_table_size('chunks')").fetchone()[0]
        out[precision] = {
            "load_s": loaded, "index_s": built,
            "graph_mb": size / 2**20, "disk_mb": (size + table) / 2**20,
        }  # fmt: skip
        print(f"pgvector {precision}: {out[precision]}", flush=True)
    return out


def pgvector_searcher(precision: str, ef: int, filtered: bool) -> Callable:
    from pgvector import Vector

    conn = pg_connect()
    conn.execute(f"set hnsw.ef_search = {ef}")
    where = "where source = %s " if filtered else ""
    sql = f"select chunk_id from chunks {where}order by {PG_ORDER[precision]} limit {K}"

    def search(query: np.ndarray, source: str) -> list[str]:
        params = [source, Vector(query)] if filtered else [Vector(query)]
        return [row[0] for row in conn.execute(sql, params)]

    plan = conn.execute(
        "explain " + sql,
        ["slack", Vector(np.ones(1024, np.float32))] if filtered else [Vector(np.ones(1024))],
    ).fetchall()
    steps = " / ".join(r[0].split("(cost")[0].strip() for r in plan[:2])  # no 1,024 numbers
    print(f"pgvector {precision} ef={ef} filtered={filtered}: {steps}")
    return search


# ---------------------------------------------------------------- searching and scoring


def config_name(store: str, precision: str, ef: int, filtered: bool) -> str:
    return f"{store}-{precision}-ef{ef}" + ("-filtered" if filtered else "")


def rankings_path(name: str) -> Path:
    return cache() / "rankings" / f"{name}.jsonl"


def exact_rankings(questions, queries, vectors, chunks, sources, filtered: bool) -> dict:
    """numpy over every vector: the answer approximate search should give."""
    name = "exact" + ("-filtered" if filtered else "")
    path = rankings_path(name)
    if path.exists():
        return {r.question_id: r for r in map(Ranking.model_validate_json, path.open())}
    filters = question_sources(questions, chunks, sources)
    source_array = np.asarray(sources)
    rows_of = {s: np.flatnonzero(source_array == s) for s in set(filters)}
    out = []
    for q, query, source in zip(questions, queries, filters, strict=True):
        start = time.perf_counter()
        if filtered:
            rows, _ = top_k(vectors[rows_of[source]], query, K)
            rows = rows_of[source][rows]
        else:
            rows, _ = top_k(vectors, query, K)
        latency = (time.perf_counter() - start) * 1000
        ids = [chunks[row].chunk_id for row in rows]
        out.append(Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency))
    save(path, out)
    return {r.question_id: r for r in out}


def search_all(questions, queries, filters) -> None:
    searchers = {"opensearch": opensearch_searcher, "pgvector": pgvector_searcher}
    for store in STORES:
        if not (cache() / f"build-{store}.json").exists():
            print(f"{store}: not loaded, skipping")
            continue
        for precision in PRECISIONS:
            for filtered in (False, True):
                for ef in EF_SEARCH:
                    name = config_name(store, precision, ef, filtered)
                    if rankings_path(name).exists():
                        continue
                    search = searchers[store](precision, ef, filtered)
                    for query, source in list(zip(queries, filters, strict=True))[:WARM_UP]:
                        search(query, source)
                    out = []
                    for q, query, source in zip(questions, queries, filters, strict=True):
                        start = time.perf_counter()
                        ids = search(query, source)
                        latency = (time.perf_counter() - start) * 1000
                        out.append(
                            Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency)
                        )
                    save(rankings_path(name), out)
                    print(f"{name}: searched", flush=True)


def overlap(found: Sequence[str], truth: Sequence[str], k: int) -> float:
    """Share of the exact top k that approximate search also put in its top k."""
    truth_k = set(truth[:k])
    return len(truth_k & set(found[:k])) / len(truth_k) if truth_k else 1.0


def report() -> dict:
    questions = dev_questions()
    chunks, _ = subset_vectors()
    by_id = {c.chunk_id: c for c in chunks}
    wanted = {d for q in questions for d in q.gold_doc_ids}
    gold = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in wanted}
    keyword = load_rankings(SUBSET_STRATEGY, "bm25")
    builds = {
        s: json.loads((cache() / f"build-{s}.json").read_text())
        for s in STORES
        if (cache() / f"build-{s}.json").exists()
    }
    result: dict = {"builds": builds, "runs": {}}

    print("### Building, 207,927 vectors of 1,024 numbers, M=16, ef_construction=128\n")
    print("| store | precision | load s | index s | graph MB | disk MB |\n" + "| --- " * 6 + "|")
    for store, rows in builds.items():
        for precision, b in rows.items():
            print(
                f"| {store} | {precision} | {b['load_s']:.0f} | {b['index_s']:.0f} | "
                f"{b['graph_mb']:.0f} | {b['disk_mb']:.0f} |"
            )

    for filtered in (False, True):
        suffix = "-filtered" if filtered else ""
        truth = {
            r.question_id: r for r in map(Ranking.model_validate_json, rankings_path(
                "exact" + suffix).open())
        }  # fmt: skip
        names = ["exact" + suffix] + [
            config_name(s, p, ef, filtered)
            for s in builds
            for p in PRECISIONS
            for ef in EF_SEARCH
            if rankings_path(config_name(s, p, ef, filtered)).exists()
        ]
        title = "filtered to the first gold document's source" if filtered else "no filter"
        print(f"\n### Searches, {title}, {len(questions)} dev questions, top {K}\n")
        print(
            "| config | overlap@10 | overlap@100 | short lists | dense recall@10 | "
            "fused recall@10 | fused facts in 5000 | P50 ms | P95 ms | P99 ms |\n"
            + "| --- " * 10
            + "|"
        )
        for name in names:
            found = {
                r.question_id: r
                for r in map(Ranking.model_validate_json, rankings_path(name).open())
            }
            row: dict[str, float] = {}
            o10, o100, short, dense, fused, facts = [], [], 0, [], [], []
            for q in questions:
                ids, exact = found[q.question_id].chunk_ids, truth[q.question_id].chunk_ids
                o10.append(overlap(ids, exact, 10))
                o100.append(overlap(ids, exact, K))
                short += len(ids) < min(K, len(exact))
                text = "\n".join(gold[d] for d in q.gold_doc_ids)
                dense.append(score_ranking(q, ids, by_id, by_id, text)["recall@10"])
                if not filtered:
                    both = fuse([ids, keyword[q.question_id].chunk_ids])[:DEPTH]
                    scored = score_ranking(q, both, by_id, by_id, text)
                    fused.append(scored["recall@10"])
                    facts.append(scored["facts in 5000"])
            times = [r.latency_ms or 0.0 for r in found.values()]
            row = {
                "overlap@10": float(np.mean(o10)), "overlap@100": float(np.mean(o100)),
                "short lists": short, "dense recall@10": float(np.mean(dense)),
                "fused recall@10": float(np.mean(fused)) if fused else None,
                "fused facts in 5000": float(np.mean(facts)) if facts else None,
                "p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95),
                "p99_ms": percentile(times, 99),
            }  # fmt: skip
            result["runs"][name] = row
            cells = [
                f"{row['overlap@10']:.3f}", f"{row['overlap@100']:.3f}", str(short),
                f"{row['dense recall@10']:.3f}",
                "-" if row["fused recall@10"] is None else f"{row['fused recall@10']:.3f}",
                "-" if row["fused facts in 5000"] is None else f"{row['fused facts in 5000']:.3f}",
                f"{row['p50_ms']:.1f}", f"{row['p95_ms']:.1f}", f"{row['p99_ms']:.1f}",
            ]  # fmt: skip
            print(f"| {name} | " + " | ".join(cells) + " |")
    print("\nexact = numpy in this process, no network; the stores are timed from the client.")
    out = load_config().paths.cache / "metrics" / "stores.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="compare vector stores on the 50K subset")
    commands = cli.add_subparsers(dest="command", required=True)
    load = commands.add_parser("load", help="load the vectors and build the graphs")
    load.add_argument("store", choices=STORES)
    commands.add_parser("search", help="search every dev question in every loaded store")
    commands.add_parser("report")
    args = cli.parse_args()
    if args.command == "report":
        report()
        return
    chunks, vectors = subset_vectors()
    sources = chunk_sources(chunks)
    cache().mkdir(parents=True, exist_ok=True)
    if args.command == "load":
        loaders = {"opensearch": load_opensearch, "pgvector": load_pgvector}
        build = loaders[args.store](chunks, sources, vectors)
        (cache() / f"build-{args.store}.json").write_text(json.dumps(build, indent=2) + "\n")
        return
    questions = dev_questions()
    queries = query_vectors(questions)
    for filtered in (False, True):
        exact_rankings(questions, queries, vectors, chunks, sources, filtered)
    search_all(questions, queries, question_sources(questions, chunks, sources))


if __name__ == "__main__":
    main()
