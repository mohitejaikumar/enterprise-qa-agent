import json

import pytest

from enterprise_qa import judge, planted
from enterprise_qa.schemas import Answer, Citation, ContextChunk, Question, Sentence

MODEL = "gpt-6-luna"
TEXT = "The export job retries 3 times before it alerts the on-call engineer."
EDITED = TEXT.replace("3", "5")


def answer(qid="q1"):
    return Answer(
        question_id=qid, abstained=False, model="m", input_tokens=1, output_tokens=1, usd=0,
        latency_ms=1,
        sentences=[
            Sentence(text="Short.", citations=[Citation(chunk_id="d1")]),
            Sentence(text=TEXT, citations=[Citation(chunk_id="d1")]),
        ],
        context=[
            ContextChunk(chunk_id=d, doc_id=d, title=d, text=f"Text {d}") for d in ("d1", "d2")
        ],
    )  # fmt: skip


QUESTION = Question(
    question_id="q1", question_type="basic", sources=("slack",), question="How many retries?",
    gold_doc_ids=("d1",), gold_answer="3", answer_facts=("3 retries",),
)  # fmt: skip


def plant(kind="number", text=EDITED, chunk_id="d1"):
    return planted.Plant(
        id="P01", kind=kind, question_id="q1", sentence=2, chunk_id=chunk_id, original=TEXT,
        text=text,
    )  # fmt: skip


def test_draft_takes_one_sentence_per_answer_and_fills_every_kind():
    plants = planted.draft([answer(f"q{i}") for i in range(10)], per_kind=2, seed=1)
    assert len({p.question_id for p in plants}) == len(plants) == 10
    assert {k: sum(p.kind == k for p in plants) for k in planted.KINDS} == dict.fromkeys(
        planted.KINDS, 2
    )
    for p in plants:
        assert p.original == TEXT
        assert p.chunk_id == ("d2" if p.kind == "wrong_document" else "d1")
        assert bool(p.text) == (p.kind in ("control", "wrong_document"))


def test_the_call_holds_the_changed_sentence_and_only_the_cited_document():
    original = answer()
    call = planted.build_call(plant(), original, QUESTION, MODEL)
    data = json.loads(call.body["input"].split("Input:\n", 1)[1])
    assert [d["title"] for d in data["documents"]] == ["d1"]
    assert data["sentences"][1]["text"] == EDITED
    assert [p["id"] for p in data["pairs"]] == ["S2-C1"]
    assert "planted" not in call.body["input"]
    assert original == answer()  # the saved answer is not changed


@pytest.mark.parametrize("bad", [plant(text=""), plant(text=TEXT), plant("control")])
def test_wording_that_does_not_fit_the_kind_is_refused(bad):
    with pytest.raises(ValueError, match="does not fit"):
        planted.build_call(bad, answer(), QUESTION, MODEL)


def test_report_counts_caught_errors_and_accepted_controls():
    def result(kind, verdict):
        return planted.Result(plant=plant(kind), verdict=verdict, reason="r")

    report = planted.format_report(
        [
            result("control", "full"), result("control", "none"),
            result("number", "contradicts"), result("number", "partial"), result("number", None),
        ]
    )  # fmt: skip
    assert "| control | 2 | 1 (50%)" in report
    assert "| number | 2 | 1 (50%)" in report
    assert "Failed or missing calls: 1" in report
    assert report.count("**P01**") == 2


def test_score_reads_the_verdict_from_the_cache(tmp_path):
    cache = judge.Cache(tmp_path)
    call = planted.build_call(plant(), answer(), QUESTION, MODEL)
    assert planted.score(plant(), call, cache).verdict is None
    pairs = [{"id": "S2-C1", "reason": "says 3", "verdict": "contradicts"}]
    text = json.dumps({"pairs": pairs, "groups": []})
    response = {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
    }
    cache.put(judge.to_entry(call, response, batch=False))
    result = planted.score(plant(), call, cache)
    assert (result.verdict, result.accepted) == ("contradicts", False)
