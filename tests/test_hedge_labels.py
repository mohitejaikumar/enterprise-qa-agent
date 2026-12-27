from enterprise_qa.hedge_labels import hedged, pick
from enterprise_qa.schemas import Answer, ContextChunk, Question


def question(qid: str) -> Question:
    return Question(question_id=qid, question_type="basic", sources=(), question="q?",
                    gold_doc_ids=("g",), gold_answer="a", answer_facts=("a",))  # fmt: skip


def answer(qid: str, raw: str, docs: tuple[str, ...] = ("g",)) -> Answer:
    context = [ContextChunk(chunk_id=f"{d}#0", doc_id=d, title="t", text="x") for d in docs]
    return Answer(question_id=qid, sentences=[], abstained=False, context=context, raw=raw,
                  model="m", input_tokens=0, output_tokens=0, usd=0.0, latency_ms=0.0)  # fmt: skip


def test_hedged_needs_hedge_words_and_every_gold_document() -> None:
    q = question("q1")
    assert hedged(answer("q1", "The window is 72 hours, but this is not confirmed [1]."), q)
    assert not hedged(answer("q1", "The window is 72 hours [1]."), q)
    assert not hedged(answer("q1", "It is unclear [1].", docs=("other",)), q)


def test_pick_takes_rejected_and_accepted_up_to_the_counts() -> None:
    qs = {f"q{i}": question(f"q{i}") for i in range(6)}
    answers = [answer(f"q{i}", "unclear [1].") for i in range(6)]
    correct = {f"q{i}": i < 2 for i in range(6)}  # q0, q1 accepted; q2-q5 rejected
    chosen = pick(answers, qs, correct, rejected=3, accepted=5, seed=0)
    ids = {a.question_id for a in chosen}
    assert len(ids & {"q2", "q3", "q4", "q5"}) == 3 and {"q0", "q1"} <= ids
