"""Two retrieval changes on the full corpus, dev split only (EVALS E38): a deeper rerank, and
query rewriting (multi-query).

    uv run python -m enterprise_qa.full_retrieval_eval depth --depth 300   # Voyage rerank only
    uv run python -m enterprise_qa.full_retrieval_eval rewrite --dry-run   # Haiku, searches, rerank
    uv run python -m enterprise_qa.full_retrieval_eval report

`depth` reranks the whole fused top 300 that `retrieve run --corpus full` kept, instead of its
top 100; no search runs again, because the reranker scores a set and the set is cached.
`rewrite` asks Claude Haiku for two or three search queries per question (the same need in the
words a document would use, and one per part of a multi-part question). The question and each
query go through BM25 and k-NN, all lists are fused by plain RRF, and the fused top 100 is
reranked against the original question, as in the served stack. Every step caches per question,
so a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from enterprise_qa.chunk_eval import DEPTH, fuse
from enterprise_qa.config import load_config
from enterprise_qa.meta_eval import DEPTH_RERANK, with_header
from enterprise_qa.rerank_eval import reorder
from enterprise_qa.retrieve import Retrieved, cache, load, split_all

SPLIT = "dev"  # never the test split: these runs choose
MAX_QUERIES = 3

REWRITE_PROMPT = """\
You turn a question about one company's internal documents (Slack, Gmail, Linear, Jira, GitHub,
Confluence, Google Drive, HubSpot and call transcripts) into search queries for a keyword and
vector search. Write two or three queries:
- one that asks for the same thing in the words a document about it would likely use: the
  technical terms, tool names and phrasing of an engineer, salesperson or support agent;
- if the question asks for several things, one query for each part.
Keep every name, id, number, date, product and customer exactly as written. Each query is under
25 words. Do not answer the question.
"""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


class Rewrite(BaseModel):
    question_id: str
    queries: list[str] = []
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    latency_ms: float = 0.0
    error: str = ""


BASES = ("served", "rewrite", "rewrite-weighted")


def depth_path(depth: int, base: str = "served") -> Path:
    middle = "" if base == "served" else f"-{base}"
    return cache() / f"full-{SPLIT}{middle}-rerank{depth}.jsonl"


def rewrites_path() -> Path:
    return cache() / f"full-{SPLIT}-rewrites.jsonl"


def rewrite_path(weighted: bool = False) -> Path:
    return cache() / f"full-{SPLIT}-rewrite{'-weighted' if weighted else ''}.jsonl"


def fused_lists(lists: Sequence[Sequence[str]], rewrites: int, weighted: bool) -> list[str]:
    """RRF over the question's two lists (first) and two per rewrite. Weighted, the question's
    lists count once per rewrite, so the question holds half the vote."""
    if weighted and rewrites:
        lists = [*list(lists[:2]) * rewrites, *lists[2:]]
    return fuse(lists)[:DEPTH]


def read_rows[R: BaseModel](path: Path, schema: type[R]) -> dict[str, R]:
    if not path.exists():
        return {}
    rows = (schema.model_validate_json(line) for line in path.read_text().splitlines() if line)
    return {r.question_id: r for r in rows}  # type: ignore[attr-defined]


def rewrite_request(question: str, model: str, effort: str) -> dict[str, Any]:
    from enterprise_qa.citing import schema_request

    return schema_request(model, effort, REWRITE_PROMPT, REWRITE_SCHEMA, question, 1_000)


def parse_queries(reply: str, question: str) -> list[str]:
    """Up to MAX_QUERIES distinct queries, without blanks or a copy of the question."""
    seen = {question.strip().lower()}
    out = []
    for q in json.loads(reply)["queries"]:
        text = " ".join(str(q).split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out[:MAX_QUERIES]


def rerank_rows(
    runs: Mapping[str, Retrieved], retriever, depth: int, questions: Sequence[Any], path: Path
) -> None:
    done = read_rows(path, Retrieved)
    with path.open("a") as out:
        for n, q in enumerate(questions, start=1):
            if q.question_id in done:
                continue
            ids = runs[q.question_id].chunk_ids[:DEPTH]
            texts = [with_header(retriever.chunks[i], retriever.heads) for i in ids[:depth]]
            start = time.perf_counter()
            order = reorder(ids, retriever.score(q.question, texts), depth)
            ms = (time.perf_counter() - start) * 1000
            row = Retrieved(question_id=q.question_id, chunk_ids=order, latency_ms={"rerank": ms},
                            rerank_tokens=getattr(retriever.score, "last_tokens", 0))  # fmt: skip
            out.write(row.model_dump_json() + "\n")
            out.flush()
            if n % 50 == 0:
                print(f"{n}/{len(questions)}", flush=True)


def depth_run(depth: int, base: str = "served") -> Path:
    """Rerank the top `depth` of a cached run's fused list. Only questions with gold documents,
    since nothing else is scored here and every token is paid (E40)."""
    from enterprise_qa.retrieve import Retriever

    if base == "served":
        runs = load(SPLIT, "full")
    else:
        runs = read_rows(rewrite_path(base == "rewrite-weighted"), Retrieved)
    if not runs:
        raise SystemExit(f"no cached {base} run for the full corpus, dev")
    path = depth_path(depth, base)
    questions = [q for q in split_all(SPLIT) if q.gold_doc_ids]
    rerank_rows(runs, Retriever("full"), depth, questions, path)
    return path


def call_rewrites(dry_run: bool, workers: int = 6) -> dict[str, Rewrite]:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from enterprise_qa.answering import Budget, call_model, connect, worst_case_usd
    from enterprise_qa.spend import Ledger

    config = load_config()
    settings, price = config.answering, config.prices[config.answering.model]
    path = rewrites_path()
    rows = read_rows(path, Rewrite)
    todo = [q for q in split_all(SPLIT) if q.question_id not in rows or rows[q.question_id].error]
    requests = {q.question_id: rewrite_request(q.question, settings.model, settings.effort)
                for q in todo}  # fmt: skip
    worst = sum(worst_case_usd(r, price) for r in requests.values())
    print(f"rewrites: {len(todo)} to call, worst case ${worst:.3f}")
    if dry_run or not todo:
        return rows
    client = connect()
    budget = Budget(Ledger(config.spend.ledger, config.spend.caps_usd), settings.model, price,
                    run=f"rewrite full-{SPLIT}")  # fmt: skip
    lock = threading.Lock()

    def work(q) -> None:
        request = requests[q.question_id]
        reserved = worst_case_usd(request, price)
        budget.reserve(reserved)
        message, ms = call_model(client, request)
        usd = budget.settle(reserved, message.usage)
        usage = message.usage
        row = Rewrite(question_id=q.question_id, input_tokens=usage.input_tokens,
                      output_tokens=usage.output_tokens, usd=usd, latency_ms=ms)  # fmt: skip
        try:
            if message.stop_reason != "end_turn":
                raise ValueError(f"stop reason {message.stop_reason}")
            reply = "".join(b.text for b in message.content if b.type == "text")
            row.queries = parse_queries(reply, q.question)
        except (ValueError, KeyError, TypeError) as e:
            row.error = str(e)
        with lock, path.open("a") as f:
            f.write(row.model_dump_json() + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    rows = read_rows(path, Rewrite)
    print(f"rewrites: {sum(bool(r.error) for r in rows.values())} errors, "
          f"${sum(r.usd for r in rows.values()):.4f}")  # fmt: skip
    return rows


def rewrite_run(dry_run: bool, weighted: bool = False) -> Path | None:
    from enterprise_qa.embed_eval import encode_queries
    from enterprise_qa.retrieve import Retriever, Stopwatch

    rewrites = call_rewrites(dry_run)
    questions = split_all(SPLIT)
    if dry_run:
        print(f"searches: {len(questions)} questions, rerank top {DEPTH_RERANK} each")
        return None
    if failed := [q.question_id for q in questions if rewrites[q.question_id].error]:
        raise SystemExit(f"{len(failed)} rewrites failed, rerun to retry: {failed[:5]}")
    r = Retriever("full")
    path = rewrite_path(weighted)
    done = read_rows(path, Retrieved)
    with path.open("a") as out:
        for n, q in enumerate(questions, start=1):
            if q.question_id in done:
                continue
            texts = [q.question, *rewrites[q.question_id].queries]
            lap = Stopwatch()
            vectors = encode_queries(r.model, r.encoder, texts)
            lap("embed")
            lists = []
            for text, vector in zip(texts, vectors, strict=True):
                keyword, body, dense = r.bodies(text, vector, None)
                lists.append(
                    [h["_id"] for h in r.client.search(index=keyword, body=body)["hits"]["hits"]]
                )
                lists.append(
                    [h["_id"] for h in r.client.search(index=r.vector, body=dense)["hits"]["hits"]]
                )
            lap("search")
            fused = fused_lists(lists, len(texts) - 1, weighted)
            heads = [with_header(r.chunks[i], r.heads) for i in fused[:DEPTH_RERANK]]
            order = reorder(fused, r.score(q.question, heads), DEPTH_RERANK)
            lap("rerank")
            ms = {**lap.ms, "rewrite": rewrites[q.question_id].latency_ms, "total": lap.total()}
            row = Retrieved(question_id=q.question_id, chunk_ids=order, latency_ms=ms,
                            rerank_tokens=getattr(r.score, "last_tokens", 0))  # fmt: skip
            out.write(row.model_dump_json() + "\n")
            out.flush()
            if n % 50 == 0:
                print(f"{n}/{len(questions)}", flush=True)
    return path


def report(depth: int = 300) -> dict:
    """Each change against the served stack on the same dev questions, paired."""
    import numpy as np

    from enterprise_qa.full_corpus import FULL, REPORT_METRICS, STAGES, gold_stages
    from enterprise_qa.rerank_eval import Scorer
    from enterprise_qa.retrieval_metrics import bootstrap_means, percentile

    base = load(SPLIT, "full")
    variants = {"served stack (rerank top 100)": base}
    named = [(f"rerank top {depth}", depth_path(depth)), ("query rewriting", rewrite_path()),
             ("rewriting, question weighted", rewrite_path(True)),
             (f"rewriting + rerank top {depth}", depth_path(depth, "rewrite")),
             (f"rewriting, weighted + rerank top {depth}",
              depth_path(depth, "rewrite-weighted"))]  # fmt: skip
    for name, path in named:
        if rows := read_rows(path, Retrieved):
            variants[name] = rows
    scorer = Scorer(FULL, "whole-extras", SPLIT)
    ids = [q.question_id for q in scorer.questions]
    scores = {n: scorer.score({q: v[q].chunk_ids for q in ids}) for n, v in variants.items()
              if all(q in v for q in ids)}  # fmt: skip
    result: dict[str, Any] = {"split": SPLIT, "n": len(ids), "variants": {}}
    print(f"\n### Full corpus, {SPLIT}: {len(ids)} questions with gold documents\n")
    print("| Run | " + " | ".join(REPORT_METRICS) + " | vs served, paired 95% |")
    print("| --- |" + " ---: |" * len(REPORT_METRICS) + " --- |")
    first = next(iter(scores))
    for name, s in scores.items():
        means = {m: float(np.mean([s[q][m] for q in ids])) for m in REPORT_METRICS}
        gaps = [{m: s[q][m] - scores[first][q][m] for m in REPORT_METRICS} for q in ids]
        delta = bootstrap_means(gaps, 2_000, 0)
        cells = " | ".join(f"{means[m]:.3f}" for m in REPORT_METRICS)
        vs = "" if name == first else "; ".join(
            f"{m} {delta[m].mean:+.3f} ({delta[m].low:+.3f} to {delta[m].high:+.3f})"
            for m in REPORT_METRICS)  # fmt: skip
        print(f"| {name} | {cells} | {vs} |")
        stages: dict[str, int] = dict.fromkeys(STAGES, 0)
        types: dict[str, list[float]] = {}
        for q in scorer.questions:
            for st in gold_stages(variants[name][q.question_id].chunk_ids, q.gold_doc_ids):
                stages[st] += 1
            types.setdefault(q.question_type, []).append(s[q.question_id]["recall@10"])
        runs = variants[name].values()
        steps = [st for st in ("rerank", "search", "rewrite")
                 if all(st in r.latency_ms for r in runs)]  # fmt: skip
        latency = {st: {p: percentile([r.latency_ms[st] for r in runs], p) for p in (50, 99)}
                   for st in steps}  # fmt: skip
        tokens = float(np.mean([r.rerank_tokens for r in runs]))
        result["variants"][name] = {
            "means": means, "delta": {m: delta[m].model_dump() for m in REPORT_METRICS},
            "stages": stages, "recall@10 by type": {t: float(np.mean(v)) for t, v in types.items()},
            "latency_ms": latency, "rerank tokens per question": tokens,
        }  # fmt: skip
    print(
        "\n| Run | Gold documents: "
        + " / ".join(STAGES)
        + " | Rerank tokens | Latency P50 / P99 ms |"
    )
    print("| --- | --- | ---: | --- |")
    for name, v in result["variants"].items():
        lat = "; ".join(f"{k} {x[50]:,.0f} / {x[99]:,.0f}" for k, x in v["latency_ms"].items())
        st = " / ".join(str(v["stages"][s]) for s in STAGES)
        print(f"| {name} | {st} | {v['rerank tokens per question']:,.0f} | {lat} |")
    print("\nRecall@10 by type:")
    for t in sorted(result["variants"][first]["recall@10 by type"]):
        print(f"- {t}: " + ", ".join(f"{n} {v['recall@10 by type'][t]:.3f}"
                                     for n, v in result["variants"].items()))  # fmt: skip
    out = load_config().paths.cache / "metrics" / f"full-retrieval-{SPLIT}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="rerank depth and query rewriting, full corpus, dev")
    commands = cli.add_subparsers(dest="command", required=True)
    depth = commands.add_parser("depth", help="rerank the cached fused top N")
    depth.add_argument("--depth", type=int, default=300, choices=(100, 200, 300))
    depth.add_argument("--base", choices=BASES, default="served", help="whose fused list")
    rewrite = commands.add_parser("rewrite", help="multi-query search, then rerank top 100")
    rewrite.add_argument("--dry-run", action="store_true")
    rewrite.add_argument("--weighted", action="store_true", help="the question holds half the vote")
    rep = commands.add_parser("report", help="paired comparison against the served stack")
    rep.add_argument("--depth", type=int, default=300)
    args = cli.parse_args()
    if args.command == "depth":
        depth_run(args.depth, args.base)
    elif args.command == "rewrite":
        rewrite_run(args.dry_run, args.weighted)
    else:
        report(args.depth)


if __name__ == "__main__":
    main()
