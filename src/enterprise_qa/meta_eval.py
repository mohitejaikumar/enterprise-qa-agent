"""Metadata in searchable text, on the dev questions (EVALS E15).

    uv run python -m enterprise_qa.meta_eval run
    uv run python -m enterprise_qa.meta_eval report

Each document gets a one-line header from its parsed metadata (source, author, date, status,
labels and the source's own fields, such as a Jira key or a call's customer), put in front of
each chunk's title and text. The base is the chosen stack on `blocks-400-extras` (D24). Two
changes are measured, neither needing new vectors:

- `bm25`: the keyword index reads header + title + text; the vector search is unchanged.
- `bm25+rerank`: the reranker also reads the header.

Putting the header into the vectors means embedding every chunk again, so it waits for these.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from enterprise_qa.bm25 import INDEX_BODY, connect, search_body
from enterprise_qa.chunk_eval import DEPTH, Ranking, fuse
from enterprise_qa.chunking import Chunk, load_chunks
from enterprise_qa.config import load_config
from enterprise_qa.eval_sets import load_subset
from enterprise_qa.parsing.base import ParsedDocument
from enterprise_qa.parsing.run import iter_parsed
from enterprise_qa.rerank_eval import (
    METRICS,
    Scorer,
    doc_ranks,
    interval,
    load_run,
    mean,
    paired,
    reorder,
    reranker,
    run_path,
)
from enterprise_qa.stack_eval import load, split_questions, timed

BASE = "blocks-400-extras"  # D24
GOLD = "whole-extras"
SPLIT = "dev"
MODEL, DEPTH_RERANK = "rerank-3-lite", 100  # D23
FIELD_CHARS = 80  # a long field value (a list of links) is cut, so the header stays short
SOURCE_NAMES = {
    "slack": "Slack", "gmail": "Gmail", "jira": "Jira", "confluence": "Confluence",
    "github": "GitHub", "linear": "Linear", "hubspot": "HubSpot",
    "google_drive": "Google Drive", "fireflies": "Fireflies",
}  # fmt: skip


def cache() -> Path:
    return load_config().paths.cache / "metadata"


def header(doc: ParsedDocument) -> str:
    """One line of metadata, most useful first, empty parts left out."""

    def day(when: datetime | None) -> str | None:
        return when.date().isoformat() if when else None

    parts = [
        ("Source", SOURCE_NAMES.get(doc.source, doc.source)),
        ("Author", doc.author),
        ("Date", day(doc.created_at)),
        ("Updated", day(doc.updated_at) if doc.updated_at != doc.created_at else None),
        ("Status", doc.status),
        ("Labels", ", ".join(doc.labels) or None),
    ]
    parts += [(name.replace("_", " "), value[:FIELD_CHARS]) for name, value in doc.fields.items()]
    return " | ".join(f"{name}: {value}" for name, value in parts if value)


def headers() -> dict[str, str]:
    """The header of every subset document, built once and cached."""
    path = cache() / "headers.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {doc.doc_id: header(doc) for doc in iter_parsed(load_subset())}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out) + "\n")
    return out


def with_header(chunk: Chunk, heads: Mapping[str, str]) -> str:
    return f"{heads[chunk.doc_id]}\n{chunk.titled}"


def keyword_rankings(chunks: Sequence[Chunk], heads: Mapping[str, str]) -> list[Ranking]:
    from opensearchpy.helpers import streaming_bulk

    client, index = connect(), f"chunks-{BASE}-meta"
    client.indices.delete(index=index, ignore_unavailable=True)
    client.indices.create(index=index, body=INDEX_BODY)
    actions = (
        {"_index": index, "_id": c.chunk_id, "_source": {"text": with_header(c, heads)}}
        for c in chunks
    )
    for _ in streaming_bulk(client, actions, chunk_size=2_000):
        pass  # raises on any failure
    client.indices.refresh(index=index)
    if (count := client.count(index=index)["count"]) != len(chunks):
        raise SystemExit(f"{index} holds {count:,} chunks, expected {len(chunks):,}")
    questions = split_questions(SPLIT)

    def search(i: int) -> list[str]:
        body = search_body(questions[i].question, DEPTH)
        return [h["_id"] for h in client.search(index=index, body=body)["hits"]["hits"]]

    return timed(questions, search)


def save(path: Path, rows: Sequence[Ranking]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def load_rankings(path: Path) -> dict[str, list[str]]:
    rows = [Ranking.model_validate_json(line) for line in path.read_text().splitlines()]
    return {r.question_id: r.chunk_ids for r in rows}


def run() -> None:
    chunks = load_chunks(BASE)
    by_id = {c.chunk_id: c for c in chunks}
    heads = headers()
    bm25_path = cache() / f"{SPLIT}-bm25.jsonl"
    if not bm25_path.exists():
        save(bm25_path, keyword_rankings(chunks, heads))
    bm25 = load_rankings(bm25_path)
    dense = {q: r.chunk_ids for q, r in load(SPLIT, "dense", BASE).items()}
    fused = {q: fuse([bm25[q], dense[q]])[:DEPTH] for q in bm25}
    save(
        cache() / f"{SPLIT}-fused.jsonl",
        [Ranking(question_id=q, chunk_ids=ids) for q, ids in fused.items()],
    )
    for name, text in (
        ("bm25", lambda c: c.titled),
        ("bm25+rerank", lambda c: with_header(c, heads)),
    ):
        path = cache() / f"{SPLIT}-{name}-{MODEL}-top{DEPTH_RERANK}.jsonl"
        if path.exists():
            continue
        score = reranker(MODEL)
        lines = []
        for q in split_questions(SPLIT):
            ids = fused[q.question_id]
            scores = score(q.question, [text(by_id[i]) for i in ids[:DEPTH_RERANK]])
            order = reorder(ids, scores, DEPTH_RERANK)
            tokens = getattr(score, "last_tokens", 0)
            row = {"question_id": q.question_id, "chunk_ids": order, "latency_ms": 0.0}
            lines.append(json.dumps({**row, "tokens": tokens}) + "\n")
        path.write_text("".join(lines))
        print(f"{name}: reranked", flush=True)


def report() -> dict:
    scorer = Scorer(BASE, GOLD)
    heads = headers()
    base_fused = {q: r.chunk_ids for q, r in load(SPLIT, "fused", BASE).items()}
    base_reranked, _, _ = load_run(run_path(MODEL, DEPTH_RERANK, BASE))
    rows: dict[str, Mapping[str, Sequence[str]]] = {
        "base, fused": base_fused,
        "header in BM25, fused": load_rankings(cache() / f"{SPLIT}-fused.jsonl"),
        "base, reranked": base_reranked,
    }
    for name, label in (("bm25", "header in BM25"), ("bm25+rerank", "header in BM25 and reranker")):
        rankings, _, _ = load_run(cache() / f"{SPLIT}-{name}-{MODEL}-top{DEPTH_RERANK}.jsonl")
        rows[f"{label}, reranked"] = rankings
    scores = {name: scorer.score(r) for name, r in rows.items()}
    print(f"### Metadata header, {len(scorer.questions)} dev questions, facts against {GOLD}\n")
    print("| run | " + " | ".join(METRICS) + " |\n" + "| --- " * (len(METRICS) + 1) + "|")
    for name, s in scores.items():
        print(f"| {name} | " + " | ".join(f"{mean(s, m):.3f}" for m in METRICS) + " |")
    pairs = (
        ("header in BM25, fused", "base, fused"),
        ("header in BM25, reranked", "base, reranked"),
        ("header in BM25 and reranker, reranked", "base, reranked"),
    )
    print("\nminus base (95% interval of the paired difference)\n")
    print("| run | recall@10 | mrr | facts in 5000 |\n| --- | --- | --- | --- |")
    diffs = {}
    for run_name, base_name in pairs:
        d = paired(scores[run_name], scores[base_name])
        diffs[run_name] = d
        cells = " | ".join(interval(d[m]) for m in ("recall@10", "mrr", "facts in 5000"))
        print(f"| {run_name} | {cells} |")
    types = sorted({q.question_type for q in scorer.questions})
    print("\nrecall@10 by question type\n")
    print("| type | n | " + " | ".join(scores) + " |\n" + "| --- " * (len(scores) + 2) + "|")
    for t in types:
        ids = [q.question_id for q in scorer.questions if q.question_type == t]
        cells = " | ".join(f"{mean(s, 'recall@10', ids):.3f}" for s in scores.values())
        print(f"| {t} | {len(ids)} | {cells} |")
    best = "header in BM25 and reranker, reranked"
    moves = []
    for q in scorer.questions:
        before = doc_ranks(rows["base, reranked"][q.question_id], scorer.chunks)
        after = doc_ranks(rows[best][q.question_id], scorer.chunks)
        for doc in q.gold_doc_ids:
            was, now = before.get(doc, 999), after.get(doc, 999)
            if min(was, now) <= 10 and was != now:
                moves.append((now - was, q.question_id, q.question_type, doc, was, now))
    moves.sort()
    print(f"\ngold documents whose rank moved within the top 10, base -> {best}\n")
    for label, chosen in (("most improved", moves[:5]), ("most worsened", moves[::-1][:5])):
        print(f"{label}:")
        for _, qid, qtype, doc, was, now in chosen:
            print(f"  - `{qid}` ({qtype}): `{doc}` {was} -> {now} | {heads[doc][:100]}")
    result = {
        "means": {n: {m: mean(s, m) for m in METRICS} for n, s in scores.items()},
        "minus base": diffs,
        "moves": [m[1:] for m in moves],
    }
    path = load_config().paths.cache / "metrics" / "metadata.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="metadata in searchable text, on dev")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="index, search and rerank with the metadata header")
    commands.add_parser("report")
    args = cli.parse_args()
    if args.command == "run":
        run()
    else:
        report()


if __name__ == "__main__":
    main()
