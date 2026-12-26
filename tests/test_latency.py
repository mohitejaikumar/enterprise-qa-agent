import json

import pytest

from enterprise_qa import latency
from enterprise_qa.events import Done


def done(n: int, **fields) -> Done:
    base = {
        "request_id": f"r{n}", "question": f"q{n}", "tag": "load", "verdict": "sufficient",
        "style": "plain", "abstained": False, "ttft_ms": 100.0 * n, "answer_ms": 200.0 * n,
        "total_ms": 300.0 * n, "usd": 0.01,
        "ms": {"embed": 10.0 * n, "retrieve": 50.0 * n, "answer": 150.0 * n, "quotes": 90.0 * n},
    }  # fmt: skip
    return Done.model_validate(base | fields)


ROWS = [
    done(1),
    done(2),
    done(3, abstained=True, verdict="insufficient", ms={"embed": 30.0, "retrieve": 150.0}),
    done(4, error="answer: overloaded", ms={"embed": 1000.0}, total_ms=5000.0, usd=0.0),
]


def test_stage_table_skips_missing_stages_and_error_rows():
    table = latency.stage_table(ROWS)
    assert table["embed"]["n"] == 3  # the error row's 1000 ms is not counted
    assert table["embed"]["max"] == 30.0
    assert table["quotes"]["n"] == 2  # skipped on the abstention
    assert "bm25" not in table and "s2" not in table  # no row ran them
    assert table["end to end"] == pytest.approx(
        {"n": 3, "p50": 600.0, "p95": 870.0, "p99": 894.0, "mean": 600.0, "max": 900.0}
    )


def test_stage_table_orders_stages_then_request_milestones():
    assert list(latency.stage_table(ROWS)) == [
        "embed", "retrieve", "answer", "quotes", "ttft", "answer ready", "end to end",
    ]  # fmt: skip


def test_stage_table_leaves_out_missing_milestones():
    table = latency.stage_table([done(1, ttft_ms=None, answer_ms=None)])
    assert "ttft" not in table and "answer ready" not in table
    assert table["end to end"]["n"] == 1


def test_counts():
    summary = latency.counts(ROWS)
    assert summary["requests"] == 4
    assert summary["errors"] == 1
    assert summary["abstentions"] == 1
    assert summary["verdicts"] == {"sufficient": 3, "insufficient": 1}
    assert summary["styles"] == {"plain": 4}
    assert summary["usd_total"] == pytest.approx(0.03)
    assert summary["usd_mean"] == pytest.approx(0.0075)


def test_format_table_rounds_to_whole_ms():
    text = latency.format_table({"embed": latency.summarize([10.0, 1234.0])})
    assert text.splitlines()[2] == "| embed | 2 | 622 | 1,173 | 1,222 | 622 | 1,234 |"


def test_load_rows_filters_by_tag_and_skips_bad_lines(tmp_path):
    path = tmp_path / "log.jsonl"
    lines = [
        done(1).model_dump_json(),
        done(2, tag="other").model_dump_json(),
        '{"kind": "done", "request_id": "r9", "ques',  # cut off mid-write
        "",
    ]
    path.write_text("\n".join(lines) + "\n")
    rows, bad = latency.load_rows(path, "load")
    assert [r.request_id for r in rows] == ["r1"]
    assert bad == 1
    assert len(latency.load_rows(path)[0]) == 2


def test_report_writes_json(tmp_path, capsys):
    log, out = tmp_path / "log.jsonl", tmp_path / "metrics" / "latency-load.json"
    log.write_text("".join(r.model_dump_json() + "\n" for r in ROWS))
    latency.report(log, "load", out)
    record = json.loads(out.read_text())
    assert record["requests"] == 4 and record["errors"] == 1
    assert record["stages"]["end to end"]["p95"] == 870.0
    assert "| end to end | 3 |" in capsys.readouterr().out


def test_parse_sse_events_comments_and_multiline_data():
    stream = [
        ": keepalive",
        "event: sources",
        'data: {"blocks": []}',
        "",
        "",
        "event: token",
        'data: {"text": "Hi"}\r\n',
        "",
        "data: line one",
        "data: line two",
        "",
        "event: done",
        'data: {"total_ms": 1}',
    ]
    assert list(latency.parse_sse(stream)) == [
        ("sources", '{"blocks": []}'),
        ("token", '{"text": "Hi"}'),
        ("message", "line one\nline two"),
        ("done", '{"total_ms": 1}'),  # flushed at the end without a closing blank line
    ]


def test_parse_sse_keeps_spaces_after_the_first_and_colons_in_data():
    stream = ["event:token", 'data:  {"text": " a: b"}', ""]
    assert list(latency.parse_sse(stream)) == [("token", ' {"text": " a: b"}')]


def test_a_step_passes_within_the_target_and_fails_above_it():
    ttfts = [8000.0] * 99 + [11000.0]
    ok = latency.ramp_step(4, 120, ttfts, [11000.0] * 100, 0, 12000, 0.01)
    assert ok["passed"] and ok["finished"] == 100 and ok["per_s"] == 100 / 120

    slow = latency.ramp_step(4, 120, [8000.0] * 98 + [15000.0] * 2, [11000.0] * 100, 0, 12000, 0.01)
    assert not slow["passed"] and "ttft P99" in slow["why"]


def test_a_step_fails_on_errors_even_when_fast():
    row = latency.ramp_step(8, 120, [5000.0] * 98, [9000.0] * 98, 2, 12000, 0.01)
    assert row["error_rate"] == 0.02 and not row["passed"] and "errors" in row["why"]


def test_a_step_where_nothing_started_fails():
    row = latency.ramp_step(16, 120, [], [], 3, 12000, 0.01)
    assert not row["passed"] and row["ttft_p99"] is None
    assert "| 16 | 3 |" in latency.format_ramp([row | {"retries": {}}])


def test_retries_are_counted_inside_the_window_only(tmp_path):
    from enterprise_qa import retries

    log = tmp_path / "retries.jsonl"
    retries.note("voyage", "rerank-3-lite", 429, 1, path=log)
    retries.note("voyage", "rerank-3-lite", 429, 2, path=log)
    retries.note("anthropic", "claude-haiku-5-5", 529, 1, path=log)
    stamps = [json.loads(line)["at"] for line in log.read_text().splitlines()]
    assert latency.count_retries(log, stamps[0], "9999") == {
        "voyage/rerank-3-lite": 2,
        "anthropic/claude-haiku-5-5": 1,
    }
    assert latency.count_retries(log, "0000", stamps[0]) == {}
    assert latency.count_retries(tmp_path / "missing.jsonl", "0000", "9999") == {}
