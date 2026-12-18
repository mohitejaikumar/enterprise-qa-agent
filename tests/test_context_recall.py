import json

import pytest

from enterprise_qa import context_recall as cr
from enterprise_qa import judge
from enterprise_qa.schemas import ContextChunk, Question

MODEL = "gpt-6-luna"


def question(qid="q1", facts=("The limit is 5.", "It resets daily."), kind="basic", gold=("d1",)):
    return Question(
        question_id=qid, question_type=kind, sources=("slack",), question=f"Limit in {qid}?",
        gold_doc_ids=gold, gold_answer="GOLD-ANSWER", answer_facts=facts,
    )  # fmt: skip


def context(qid="q1", docs=("d1", "d9")):
    chunks = [ContextChunk(chunk_id=d, doc_id=d, title=f"T {d}", text=f"Text {d}") for d in docs]
    return cr.Context(question_id=qid, context=chunks)


def response(*verdicts):
    facts = [{"id": f"F{i}", "reason": "r", "verdict": v} for i, v in enumerate(verdicts, 1)]
    text = json.dumps({"facts": facts})
    return {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


@pytest.fixture
def cache(tmp_path):
    return judge.Cache(tmp_path)


def scored(cache, q, c, *verdicts):
    cache.put(judge.to_entry(cr.build_call(c, q, MODEL), response(*verdicts), batch=False))
    return cr.score(c, q, MODEL, cache)


@pytest.mark.parametrize(
    ("fact", "kept"),
    [
        ("The limit is 5.", True),
        ("The answer must state that the limit is 5.", True),
        ("Console must not emit audit events.", True),
        ("If the consumer reconnects, telemetry must emit stream.resume.", True),
        ("The answer must not claim the limit is 6.", False),
        ("The final answer should not mention 6.", False),
        ("The answer may mention that it was 4.", False),
        ("If the answer mentions older limits, it must call them outdated.", False),
    ],
)
def test_only_facts_that_state_information_are_kept(fact, kept):
    assert cr.information_facts(question(facts=(fact,))) == ([fact] if kept else [])


def test_unanswerable_questions_have_no_usable_facts():
    assert cr.information_facts(question(kind="info_not_found", gold=())) == []


def test_recall_by_hand(cache):
    result = scored(cache, question(gold=("d1", "d2")), context(), "found", "missing")
    assert result.recall == 0.5
    assert result.document_recall == 0.5  # d1 of d1 and d2


def test_facts_can_be_found_without_the_gold_document(cache):
    result = scored(cache, question(gold=("d7",)), context(), "found", "found")
    assert (result.recall, result.document_recall) == (1.0, 0.0)


def test_missing_verdict_is_an_error_and_not_a_score(cache):
    result = scored(cache, question(), context(), "found")
    assert result.error and result.facts == []
    good = scored(cache, question("q2"), context("q2"), "found", "found")
    report = cr.format_report([result, good])
    assert "| all | 1 | 2 | 1.000" in report
    assert "Failed or missing calls: 1" in report


def test_report_averages_questions_not_facts(cache):
    one = scored(cache, question("q1", ("A.",)), context("q1"), "missing")
    three = scored(cache, question("q2", ("A.", "B.", "C.")), context("q2"), *["found"] * 3)
    assert "| all | 2 | 4 | 0.500" in cr.format_report([one, three])


def test_judge_sees_no_gold_label_and_no_rank():
    q, c = question(), context()
    reversed_ = cr.Context(question_id="q1", context=c.context[::-1])
    call = cr.build_call(c, q, MODEL)
    assert call.key == cr.build_call(reversed_, q, MODEL).key
    assert "GOLD-ANSWER" not in call.body["input"] and "d9" in call.body["input"]


def test_k_keeps_the_best_chunks_and_refuses_short_contexts(tmp_path):
    path = tmp_path / "contexts.jsonl"
    path.write_text(context().model_dump_json() + "\n")
    assert [c.doc_id for c in cr.load_contexts(path, 1)["q1"].context] == ["d1"]
    with pytest.raises(ValueError, match="fewer than 3"):
        cr.load_contexts(path, 3)


def test_shuffled_control_never_keeps_its_own_context():
    contexts = {f"q{i}": context(f"q{i}", (f"d{i}",)) for i in range(5)}
    shuffled = cr.shuffled_contexts(contexts)
    assert {c.context[0].doc_id for c in shuffled.values()} == {f"d{i}" for i in range(5)}
    assert all(shuffled[q].context != contexts[q].context for q in contexts)
