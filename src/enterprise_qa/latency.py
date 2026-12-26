"""Latency report of the app's request log, per stage, for a load test run (Phase 4).

    uv run python -m enterprise_qa.latency --tag load
    uv run python -m enterprise_qa.latency --log data/logs/app-requests.jsonl --out baseline

The server appends every `done` event to data/logs/app-requests.jsonl. This reads the rows
with the tag a load test sent (all rows without --tag) and prints, per stage, n, P50, P95, P99,
mean and max in ms: the stage durations in `ms` (embed ... quotes), then ttft, answer ready
and end to end, which count from the request's start. A stage a request skipped (quotes on an
abstention) is left out of that stage's numbers only. Rows with an error are counted, not
timed: a request that failed early would make the latency look better than it is.

The numbers also go to data/cache/metrics/latency-{--out, else the tag, else all}.json.
`parse_sse` reads the event stream; it lives here so tests can use it without importing
locust, which patches the standard library when imported.
"""

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from pydantic import ValidationError

from enterprise_qa.config import load_config
from enterprise_qa.events import Done
from enterprise_qa.retrieval_metrics import percentile

STAGES = ("embed", "bm25", "knn", "rerank", "retrieve", "context", "s2", "answer", "quotes")
ENDS = {"ttft": "ttft_ms", "answer ready": "answer_ms", "end to end": "total_ms"}
COLUMNS = ("n", "p50", "p95", "p99", "mean", "max")

Table = dict[str, dict[str, float]]


def log_path() -> Path:
    return load_config().paths.cache.parent / "logs" / "app-requests.jsonl"


def out_path(name: str) -> Path:
    return load_config().paths.cache / "metrics" / f"latency-{name}.json"


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield (event, data) per server-sent event; data lines are joined with newlines.

    A blank line ends an event, a line starting with ':' is a keepalive comment, and an event
    without an `event:` line is named 'message', as in the SSE spec.
    """
    event, data = "", []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                yield event or "message", "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:  # the stream ended without the closing blank line
        yield event or "message", "\n".join(data)


def load_rows(path: Path, tag: str | None = None) -> tuple[list[Done], int]:
    """Rows of the request log with the tag (all if None), and the count of unreadable lines."""
    rows, bad = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = Done.model_validate_json(line)
        except ValidationError:
            bad += 1  # e.g. a line the server was still writing
            continue
        if tag is None or row.tag == tag:
            rows.append(row)
    return rows, bad


def summarize(values: Sequence[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "mean": math.fsum(values) / len(values),
        "max": max(values),
    }


def stage_table(rows: Sequence[Done]) -> Table:
    """Percentiles per stage over the rows without an error; stages no row has are left out."""
    ok = [r for r in rows if not r.error]
    columns: dict[str, list[float]] = {s: [r.ms[s] for r in ok if s in r.ms] for s in STAGES}
    for name, field in ENDS.items():
        columns[name] = [v for r in ok if (v := getattr(r, field)) is not None]
    return {name: summarize(values) for name, values in columns.items() if values}


def counts(rows: Sequence[Done]) -> dict:
    usd = math.fsum(r.usd for r in rows)
    return {
        "requests": len(rows),
        "errors": sum(bool(r.error) for r in rows),
        "abstentions": sum(r.abstained is True for r in rows),
        "verdicts": dict(Counter(r.verdict or "-" for r in rows).most_common()),
        "styles": dict(Counter(r.style or "-" for r in rows).most_common()),
        "usd_total": usd,
        "usd_mean": usd / len(rows) if rows else 0.0,
    }


def format_table(table: Table) -> str:
    lines = [
        "| stage | n | P50 | P95 | P99 | mean | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in table.items():
        cells = [str(int(row["n"]))] + [f"{row[c]:,.0f}" for c in COLUMNS[1:]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_counts(summary: dict) -> str:
    def spread(counter: dict[str, int]) -> str:
        return ", ".join(f"{k} {v}" for k, v in counter.items()) or "-"

    return "\n".join(
        [
            f"requests {summary['requests']}, errors {summary['errors']}, "
            f"abstentions {summary['abstentions']}",
            f"verdicts: {spread(summary['verdicts'])}",
            f"styles: {spread(summary['styles'])}",
            f"cost: ${summary['usd_total']:.4f} total, ${summary['usd_mean']:.5f} per request",
        ]
    )


def ramp_step(
    users: int,
    seconds: float,
    ttfts: Sequence[float],
    totals: Sequence[float],
    failed: int,
    target_ms: float,
    max_error_rate: float,
) -> dict:
    """Judge one step of a step load test on the requests that finished while it ran.

    It passes when the P99 time to first token is within the target and the share of failed
    requests is within the limit. `totals` holds only the requests that succeeded.
    """
    finished = len(totals) + failed
    row: dict = {
        "users": users,
        "finished": finished,
        "per_s": finished / seconds if seconds else 0.0,
        "errors": failed,
        "error_rate": failed / finished if finished else 0.0,
    }
    for name, values in (("ttft", ttfts), ("total", totals)):
        for p in (50, 95, 99):
            row[f"{name}_p{p}"] = percentile(values, p) if values else None
    if not ttfts:
        row["passed"], row["why"] = False, "no answer started in this step"
    elif row["ttft_p99"] > target_ms:
        row["passed"], row["why"] = False, f"ttft P99 {row['ttft_p99']:,.0f} ms > {target_ms:,.0f}"
    elif row["error_rate"] > max_error_rate:
        row["passed"], row["why"] = False, f"errors {row['error_rate']:.1%} > {max_error_rate:.0%}"
    else:
        row["passed"], row["why"] = True, ""
    return row


def format_ramp(rows: Sequence[dict]) -> str:
    def s(v: float | None) -> str:
        return "-" if v is None else f"{v / 1000:.1f}"

    lines = [
        "| users | finished | per s | errors | ttft P50 | ttft P95 | ttft P99 | total P95 "
        "| total P99 | retries | result |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        retried = ", ".join(f"{k} {v}" for k, v in r.get("retries", {}).items()) or "-"
        result = "pass" if r["passed"] else f"stop: {r['why']}"
        lines.append(
            f"| {r['users']} | {r['finished']} | {r['per_s']:.2f} | {r['errors']} "
            f"| {s(r['ttft_p50'])} | {s(r['ttft_p95'])} | {s(r['ttft_p99'])} "
            f"| {s(r['total_p95'])} | {s(r['total_p99'])} | {retried} | {result} |"
        )
    return "\n".join(lines)


def count_retries(path: Path, start: str, end: str) -> dict[str, int]:
    """Retries per provider/model logged in [start, end), both ISO times in UTC."""
    if not path.exists():
        return {}
    found: Counter[str] = Counter()
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line still being written
        if start <= row["at"] < end:
            found[f"{row['provider']}/{row['model']}"] += 1
    return dict(found.most_common())


def report(path: Path, tag: str | None, out: Path) -> None:
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the server and send it requests first")
    rows, bad = load_rows(path, tag)
    if not rows:
        raise SystemExit(f"no rows with tag {tag!r} in {path}")
    table, summary = stage_table(rows), counts(rows)
    if bad:
        print(f"skipped {bad} unreadable line(s) in {path}")
    print(f"tag {tag or '(all)'}, {path}\n")
    print(format_table(table) + "\n")
    print(format_counts(summary))
    out.parent.mkdir(parents=True, exist_ok=True)
    rounded = {s: {c: round(v, 1) for c, v in row.items()} for s, row in table.items()}
    record = {"tag": tag, "log": str(path), "unreadable": bad, **summary, "stages": rounded}
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nwrote {out}")


def main() -> None:
    cli = argparse.ArgumentParser(description="latency per stage from the app's request log")
    cli.add_argument("--tag", help="only rows with this tag (default: all rows)")
    cli.add_argument("--log", type=Path, help="request log (default: data/logs/app-requests.jsonl)")
    cli.add_argument("--out", help="write metrics/latency-OUT.json (default: the tag, or all)")
    args = cli.parse_args()
    report(args.log or log_path(), args.tag, out_path(args.out or args.tag or "all"))


if __name__ == "__main__":
    main()
