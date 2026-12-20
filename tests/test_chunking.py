import re

import pytest

from enterprise_qa.chunking import (
    Strategy,
    chunk_document,
    fit_blocks,
    pack_blocks,
    semantic_chunks,
    split_text,
    windows,
)
from enterprise_qa.parsing.base import Block, ParsedDocument, render_blocks, words


def tokenize(text):
    """One token per word or punctuation mark."""
    return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]


def size(text):
    return len(tokenize(text))


def message(text, author="Ana", headings=()):
    return Block(kind="message", text=text, author=author, headings=headings)


def document(*blocks):
    return ParsedDocument(
        doc_id="dsid_1", source="slack", title="support", path="slack/support/1.json", blocks=blocks
    )


def test_windows_overlap_and_cover_everything():
    text = "a b c d e f g h i j"
    assert windows(text, 4, 1, tokenize) == ["a b c d", "d e f g", "g h i j"]


def test_windows_do_not_end_with_a_piece_already_covered():
    assert windows("a b c d", 4, 2, tokenize) == ["a b c d"]


def test_windows_reject_an_overlap_that_never_advances():
    with pytest.raises(ValueError):
        windows("a b c", 2, 2, tokenize)


def test_empty_text_has_no_windows():
    assert windows("", 4, 1, tokenize) == []


def test_split_text_prefers_paragraphs_then_lines_then_sentences():
    text = "One two.\n\nThree four five. Six seven eight.\nNine"
    assert split_text(text, 5, tokenize) == [
        "One two.",
        "Three four five.",
        "Six seven eight.",
        "Nine",
    ]


def test_split_text_cuts_an_endless_sentence_anywhere():
    pieces = split_text("w " * 25, 10, tokenize)
    assert [size(p) for p in pieces] == [10, 10, 5]


def test_split_text_keeps_text_that_fits_as_it_is():
    assert split_text("a\n\nb", 5, tokenize) == ["a\n\nb"]


def test_a_split_block_keeps_author_and_headings():
    block = message("One two three. Four five six.", headings=("Rollback",))
    parts = fit_blocks([block], 8, tokenize)
    assert [p.text for p in parts] == ["One two three.", "Four five six."]
    assert {(p.author, p.headings) for p in parts} == {("Ana", ("Rollback",))}


def test_packs_hold_whole_messages_and_stay_within_the_size():
    blocks = [message(f"word{i} and some more words") for i in range(7)]
    packs = pack_blocks(blocks, 16, tokenize)
    assert [b for pack in packs for b in pack] == blocks
    assert [len(pack) for pack in packs] == [2, 2, 2, 1]
    assert all(size(render_blocks(pack)) <= 16 for pack in packs)


def test_pack_sizes_count_headings():
    blocks = [message("a b c", None, (f"Heading number {i}",)) for i in range(3)]
    packs = pack_blocks(blocks, 11, tokenize)
    assert [len(pack) for pack in packs] == [1, 1, 1]


def test_semantic_chunks_cut_at_the_change_of_topic():
    text = "Cats purr. Cats sleep. Cats eat. Ships sail. Ships sink. Ships dock."

    def similarities(texts):
        pairs = zip(texts, texts[1:], strict=False)
        return [float(a.split()[0] == b.split()[0]) for a, b in pairs]

    assert semantic_chunks(text, 10, tokenize, similarities) == [
        "Cats purr. Cats sleep. Cats eat.",
        "Ships sail. Ships sink. Ships dock.",
    ]


def test_semantic_chunks_avoid_slivers():
    text = "Odd one. " + "Same thing here. " * 5
    chunks = semantic_chunks(text, 12, tokenize, lambda t: [0.0] + [1.0] * (len(t) - 2))
    assert min(size(c) for c in chunks) >= 3


BODY = document(
    message("First point about the outage. " * 6, headings=("Summary",)),
    message("Short.", "Ben", ("Summary",)),
    message("Root cause was a bad config\nand a missing check. " * 5, "Ben", ("Cause", "Detail")),
    message("x" * 5, "Cy"),
)


@pytest.mark.parametrize("method", ["whole", "fixed", "blocks", "semantic"])
def test_no_strategy_loses_a_word(method):
    strategy = Strategy(method, size=24)
    chunks = chunk_document(BODY, strategy, tokenize, lambda t: [0.5] * (len(t) - 1))
    assert not words(BODY.text) - words("\n".join(c.text for c in chunks))
    assert [c.chunk_id for c in chunks] == [f"dsid_1#{n}" for n in range(len(chunks))]
    assert all(c.tokens == size(c.text) for c in chunks)
    if method != "whole":
        assert max(c.tokens for c in chunks) <= 24


def test_children_point_at_the_parent_that_holds_them():
    parents = {c.chunk_id: c for c in chunk_document(BODY, Strategy("blocks", size=60), tokenize)}
    children = chunk_document(BODY, Strategy("blocks", size=20, parent=60), tokenize)
    assert {c.parent_id for c in children} == set(parents)
    for child in children:
        assert not words(child.text) - words(parents[child.parent_id].text) - words("Cause Detail")


def test_title_goes_in_front_for_search():
    [chunk] = chunk_document(document(message("hi")), Strategy("whole"), tokenize)
    assert chunk.titled == "support\n\nAna: hi"
    assert chunk.text == "Ana: hi"


def test_semantic_without_a_model_is_an_error():
    with pytest.raises(ValueError):
        chunk_document(BODY, Strategy("semantic"), tokenize)
