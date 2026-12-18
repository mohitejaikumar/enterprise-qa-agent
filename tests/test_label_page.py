import re

from enterprise_qa.judge import answer_hash, parse_labels
from enterprise_qa.label_page import build_page, closest, passages
from enterprise_qa.schemas import Answer, Citation, ContextChunk, Question, Sentence

QUESTION = Question(
    question_id="q1", question_type="basic", sources=("slack",), question="How many <b>GPUs</b>?",
    gold_doc_ids=("d1",), gold_answer="Four", answer_facts=("Four",),
)  # fmt: skip
ANSWER = Answer(
    question_id="q1",
    sentences=[
        Sentence(text="It uses four GPUs.", citations=[Citation(chunk_id="d1")]),
        Sentence(text="It is in Oslo.", citations=[Citation(chunk_id="unknown-block:9")]),
    ],
    abstained=False,
    context=[ContextChunk(chunk_id="d1", doc_id="d1", title="T", text="Intro\n<script>four GPUs")],
    model="m", input_tokens=1, output_tokens=1, usd=0, latency_ms=1,
)  # fmt: skip


def test_email_line_breaks_split_passages():
    assert passages("Hi Ann\\n\\nThe quota is 4\nBye") == ["Hi Ann", "The quota is 4", "Bye"]


def test_closest_passages_share_words_with_the_sentence():
    parts = ["The weather is nice", "Quota is 4 per org", "Quota 4", "It is the one"]
    assert closest(parts, "The quota is 4 per org", n=2) == {1, 2}


def test_page_escapes_text_and_skips_citations_that_need_no_human():
    page = build_page([ANSWER], {"q1": QUESTION}, max_citations=2, seed=1)
    assert "<script>four" not in page and "How many <b>" not in page
    assert re.findall(r'data-name="([^"]+)"', page) == ["correct", "S1-C1"]


def test_abstention_asks_for_correctness_only():
    abstained = ANSWER.model_copy(update={"abstained": True})
    page = build_page([abstained], {"q1": QUESTION}, max_citations=2, seed=1)
    assert re.findall(r'data-name="([^"]+)"', page) == ["correct"]


def test_heading_is_the_one_the_label_reader_expects():
    page = build_page([ANSWER], {"q1": QUESTION}, max_citations=2, seed=1)
    heading = re.search(r'data-heading="([^"]+)"', page)
    assert heading
    hashes, labels = parse_labels(f"{heading[1]}\ncorrect: y\nS1-C1: n\n")
    assert hashes == {"q1": answer_hash(ANSWER)}
    assert labels == {("q1", "correct"): True, ("q1", "S1-C1"): False}
