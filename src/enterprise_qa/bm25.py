"""BM25 baseline on OpenSearch, matching the EnterpriseRAG-Bench paper's released scripts.

One `text` field holds title + content, with the standard analyzer and default BM25 settings.
Do not tune it: its job is to reproduce the paper's document recall.

Start the server with `docker compose up -d --wait`, then:
    uv run python -m enterprise_qa.bm25 index  [--recreate] [--subset FILE]
    uv run python -m enterprise_qa.bm25 search [--k 50]     [--subset FILE]
"""

import argparse
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import duckdb
from opensearchpy import OpenSearch
from opensearchpy.helpers import streaming_bulk
from tqdm import tqdm

from enterprise_qa.config import load_config
from enterprise_qa.data import iter_documents, load_questions
from enterprise_qa.schemas import Document, Question, Retrieval

INDEX_BODY = {
    "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
    "mappings": {"properties": {"text": {"type": "text", "analyzer": "standard"}}},
}
BULK_DOCS = 500
WARMUP_QUERIES = 20


def connect() -> OpenSearch:
    url = load_config().bm25.url
    client = OpenSearch(hosts=[url], timeout=120)
    if not client.ping():
        raise SystemExit(f"OpenSearch is not reachable at {url}. Run: docker compose up -d --wait")
    return client


def read_subset(path: Path) -> set[str]:
    """Read document ids, one per line."""
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def index_name(subset: Path | None) -> str:
    base = load_config().bm25.index
    return f"{base}-{subset.stem.lower()}" if subset else base


def output_path(subset: Path | None) -> Path:
    return (
        load_config().paths.cache / "retrieval" / f"bm25-{subset.stem if subset else 'full'}.jsonl"
    )


def corpus_size() -> int:
    row = duckdb.execute(
        "select count(distinct doc_id) from read_parquet(?)", [str(load_config().paths.documents)]
    ).fetchone()
    assert row is not None
    return row[0]


def bulk_action(index: str, doc: Document) -> dict[str, Any]:
    text = f"{doc.title}\n\n{doc.content}"
    return {"_index": index, "_id": doc.doc_id, "_source": {"text": text}}


def build_index(
    client: OpenSearch, index: str, docs: Iterable[Document], expected: int, recreate: bool = False
) -> int:
    """Index docs and return the index's document count. A complete index is left alone."""
    if client.indices.exists(index=index):
        count = client.count(index=index)["count"]
        if not recreate:
            if count == expected:
                print(f"{index} already holds {count:,} documents, skipping")
                return count
            raise SystemExit(f"{index} holds {count:,} of {expected:,} documents. Use --recreate")
        client.indices.delete(index=index)

    client.indices.create(index=index, body=INDEX_BODY)
    actions = (bulk_action(index, doc) for doc in docs)
    for _ in tqdm(
        streaming_bulk(client, actions, chunk_size=BULK_DOCS), total=expected, unit="doc"
    ):
        pass  # streaming_bulk raises on any failed document
    client.indices.refresh(index=index)

    count = client.count(index=index)["count"]
    if count != expected:
        raise SystemExit(f"{index} holds {count:,} documents, expected {expected:,}")
    return count


def search_body(question: str, k: int) -> dict[str, Any]:
    return {"query": {"match": {"text": {"query": question}}}, "size": k, "_source": False}


def parse_doc_ids(response: dict[str, Any]) -> list[str]:
    return [hit["_id"] for hit in response["hits"]["hits"]]


def search(
    client: OpenSearch, index: str, questions: list[Question], k: int
) -> Iterator[Retrieval]:
    """Search one question at a time, after an untimed warm-up on the first few."""
    for q in questions[:WARMUP_QUERIES]:
        client.search(index=index, body=search_body(q.question, k))
    for q in questions:
        start = time.perf_counter()
        response = client.search(index=index, body=search_body(q.question, k))
        latency_ms = (time.perf_counter() - start) * 1000
        yield Retrieval(
            question_id=q.question_id, doc_ids=parse_doc_ids(response), latency_ms=latency_ms
        )


def run_index(subset: Path | None, recreate: bool) -> None:
    docs: Iterable[Document] = iter_documents()
    if subset:
        wanted = read_subset(subset)
        docs = (doc for doc in docs if doc.doc_id in wanted)
        expected = len(wanted)
    else:
        expected = corpus_size()

    client, index = connect(), index_name(subset)
    start = time.perf_counter()
    count = build_index(client, index, docs, expected, recreate)
    size = client.indices.stats(index=index)["_all"]["primaries"]["store"]["size_in_bytes"]
    elapsed = time.perf_counter() - start
    print(f"{index}: {count:,} documents, {size / 1e9:.2f} GB, {elapsed:.0f}s")


def run_search(subset: Path | None, k: int) -> None:
    questions = load_questions()
    results = list(
        tqdm(search(connect(), index_name(subset), questions, k), total=len(questions), unit="q")
    )
    path = output_path(subset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in results))
    print(f"wrote {len(results)} retrievals to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 baseline on OpenSearch")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="build the index")
    index.add_argument("--recreate", action="store_true", help="drop the index and rebuild it")
    find = commands.add_parser("search", help="retrieve documents for all questions")
    find.add_argument("--k", type=int, default=50)
    for command in (index, find):
        command.add_argument("--subset", type=Path, metavar="FILE", help="doc ids, one per line")
    args = parser.parse_args()

    if args.command == "index":
        run_index(args.subset, args.recreate)
    else:
        run_search(args.subset, args.k)


if __name__ == "__main__":
    main()
