import re

import pytest

from enterprise_qa import chunk_eval
from enterprise_qa.chunk_eval import facts_found, fill_budget, fuse, score_ranking
from enterprise_qa.chunking import Chunk
from enterprise_qa.schemas import Question


@pytest.fixture(autouse=True)
def words_as_tokens(monkeypatch):
    monkeypatch.setattr(
        chunk_eval, "load_tokenizer", lambda: lambda t: [m.span() for m in re.finditer(r"\w+", t)]
    )


def chunk(id_, text, parent=None):
    return Chunk(
        chunk_id=id_, doc_id=id_.split("#")[0], title="t", text=text,
        tokens=len(text.split()), parent_id=parent,
    )  # fmt: skip


def question(gold, facts=("The limit is 600 rpm",)):
    return Question(
        question_id="q", question_type="basic", sources=("slack",), question="?",
        gold_doc_ids=gold, gold_answer="", answer_facts=facts,
    )  # fmt: skip


def test_fusion_rewards_items_found_by_both():
    assert fuse([["a", "b"], ["c", "b"]]) == ["b", "a", "c"]


def test_the_budget_cuts_the_last_chunk():
    taken = fill_budget([chunk("a#0", "one two"), chunk("b#0", "three four five")], 4)
    assert [(c.text, c.tokens) for c in taken] == [("one two", 2), ("three four", 2)]


def test_facts_ignore_words_the_gold_documents_never_use():
    gold_text = "limit 600 for Acme"
    assert facts_found(["The limit is 600 rpm"], gold_text, "600 ok") == 0.5
    assert facts_found(["The limit is 600 rpm"], gold_text, gold_text) == 1.0


def test_words_from_other_documents_do_not_count_as_facts():
    chunks = {c.chunk_id: c for c in [chunk("x#0", "limit 600 rpm"), chunk("a#0", "limit")]}
    scores = score_ranking(question(("a",)), ["x#0", "a#0"], chunks, chunks, "limit 600 rpm")
    assert scores["facts in 2000"] == pytest.approx(1 / 3)
    assert scores["recall in 2000"] == 1
    assert scores["mrr"] == 0.5


def test_a_document_ranks_where_its_best_chunk_does():
    chunks = {c.chunk_id: c for c in [chunk("x#0", "w"), chunk("x#1", "w"), chunk("a#0", "w")]}
    scores = score_ranking(question(("a",)), ["x#1", "x#0", "a#0"], chunks, chunks, "w")
    assert scores["mrr"] == 0.5


def test_children_are_read_as_their_parent_once():
    children = {c.chunk_id: c for c in [chunk("a#0", "limit", "a#0"), chunk("a#1", "600", "a#0")]}
    parents = {"a#0": chunk("a#0", "limit 600 rpm")}
    scores = score_ranking(question(("a",)), ["a#1", "a#0"], children, parents, "limit 600 rpm")
    assert scores["facts in 2000"] == 1
