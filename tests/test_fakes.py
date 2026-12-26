import asyncio
import json

from test_pipeline import pipeline

from enterprise_qa.events import Done
from enterprise_qa.fakes import FakeAnthropic, FakeEncoder, FakeReranker, Samples, _Draw


def samples() -> Samples:
    return Samples(embed=[1.0], rerank=[1.0], s2=[1.0], answer=[(1.0, 2.0)], quotes=[1.0])


def test_samples_split_the_answer_only_where_s2_ran_first(tmp_path):
    def row(tag, **fields):
        base = {"request_id": "r", "question": "q", "tag": tag, "ttft_ms": 900.0,
                "total_ms": 2000.0,
                "ms": {"embed": 10.0, "rerank": 20.0, "retrieve": 100.0, "context": 1.0,
                       "s2": 300.0, "answer": 700.0, "quotes": 50.0}}  # fmt: skip
        return Done.model_validate(base | fields).model_dump_json()

    log = tmp_path / "log.jsonl"
    lines = [row("ramp-u4"), row("ramp-a3-u4"), row("ramp-u8", error="x"), row("smoke")]
    log.write_text("\n".join(lines) + "\n")
    found = Samples.from_log(log)
    assert found.s2 == [300.0, 300.0]  # the error and the non-load rows are left out
    assert found.answer == [(499.0, 700.0)]  # 900 - 100 - 1 - 300; A3 rows give no split


def test_fake_apis_run_the_whole_pipeline(tmp_path):
    draw = _Draw(samples(), seed=1, scale=0.0)
    assert asyncio.run(FakeEncoder(draw, 8)("q")).shape == (8,)
    assert asyncio.run(FakeReranker(draw)("q", ["a", "b", "c"])) == [3.0, 2.0, 1.0]
    events = list(pipeline(tmp_path, FakeAnthropic(draw)).ask("Anything?"))
    kinds = [e.kind for e in events]
    assert kinds[:2] == ["sources", "route"] and kinds[-3:] == ["answer", "quotes", "done"]
    answer = next(e for e in events if e.kind == "answer")
    assert len(answer.sentences) in (6, 12) and all(s.blocks for s in answer.sentences)
    assert not events[-1].error
    rows = [json.loads(line) for line in (tmp_path / "spend.jsonl").read_text().splitlines()]
    assert len(rows) >= 3  # S2, the chosen answer, a quote call (the other may stop unsent)
