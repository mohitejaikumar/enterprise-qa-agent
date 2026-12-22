from enterprise_qa import stack_eval
from enterprise_qa.chunk_eval import Ranking
from enterprise_qa.schemas import Question


def question(id_: str) -> Question:
    return Question(
        question_id=id_, question_type="basic", sources=("slack",), question="?",
        gold_doc_ids=("d",), gold_answer="", answer_facts=(),
    )  # fmt: skip


def test_warm_up_queries_are_searched_but_not_recorded():
    calls: list[int] = []
    questions = [question(f"q{i}") for i in range(3)]

    def search(i: int) -> list[str]:
        calls.append(i)
        return [f"c{i}"]

    rankings = stack_eval.timed(questions, search)
    assert calls == [0, 1, 2, 0, 1, 2]  # three warm-ups, then three timed
    assert [(r.question_id, r.chunk_ids) for r in rankings] == [
        ("q0", ["c0"]), ("q1", ["c1"]), ("q2", ["c2"]),
    ]  # fmt: skip
    assert all(r.latency_ms is not None and r.latency_ms >= 0 for r in rankings)


def test_fused_latency_adds_both_searches(tmp_path, monkeypatch):
    monkeypatch.setattr(stack_eval, "cache", lambda: tmp_path)
    for search, times in (("bm25", (10.0, 30.0)), ("dense", (5.0, 1.0))):
        rows = [
            Ranking(question_id=f"q{i}", chunk_ids=["a"], latency_ms=t) for i, t in enumerate(times)
        ]
        (tmp_path / f"dev-{search}.jsonl").write_text(
            "".join(r.model_dump_json() + "\n" for r in rows)
        )
    result = stack_eval.latency("dev")
    assert result["fused"]["p50_ms"] == 23.0  # median of 15 and 31
    assert result["bm25"]["p99_ms"] > result["bm25"]["p50_ms"]
