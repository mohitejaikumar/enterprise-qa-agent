from enterprise_qa import routing
from enterprise_qa.chunking import Chunk
from enterprise_qa.schemas import Answer, ContextChunk, Sentence

HEADS = {"a": "Source: Slack | Author: Jake | Date: 2026-01-02 | Updated: 2026-01-05 | key: X-1"}


def ctx(chunk_id: str) -> ContextChunk:
    return ContextChunk(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], title="T", text="x")


def chunk(chunk_id: str, tokens: int = 100) -> Chunk:
    doc = chunk_id.split("#")[0]
    return Chunk(chunk_id=chunk_id, doc_id=doc, title="T", text="y", tokens=tokens)


def answer(*chunk_ids: str) -> Answer:
    return Answer(
        question_id="q", sentences=[Sentence(text="s")], abstained=False,
        context=[ctx(c) for c in chunk_ids], model="m", input_tokens=0, output_tokens=0,
        usd=0.0, latency_ms=0.0,
    )  # fmt: skip


def test_meta_line_keeps_source_author_and_dates_only():
    assert routing.meta_line(HEADS["a"]) == (
        "Source: Slack | Author: Jake | Date: 2026-01-02 | Updated: 2026-01-05"
    )


def test_expand_adds_unseen_chunks_of_matched_documents_only():
    by_doc = {"a": [chunk("a#0"), chunk("a#1"), chunk("a#2", 5000)], "b": [chunk("b#1")]}
    out = routing.expand([ctx("a#0"), ctx("b#0")], [1], by_doc)
    assert [c.chunk_id for c in out] == ["a#0", "b#0", "a#1"]  # a#2 is over the extra budget


def test_routes_follow_the_verdict():
    by_doc = {"a": [chunk("a#0"), chunk("a#1")]}
    a = answer("a#0")

    def row(verdict, blocks=()):
        return routing.S2Row(question_id="q", verdict=verdict, blocks=list(blocks))

    assert routing.plan(a, row("sufficient"), by_doc, HEADS).style == ""
    partial = routing.plan(a, row("partial", [1]), by_doc, HEADS)
    assert partial.style == "plain" and [c.chunk_id for c in partial.chunks] == ["a#0", "a#1"]
    versions = routing.plan(a, row("versions", [1]), by_doc, HEADS)
    assert versions.style == "versions" and "Updated: 2026-01-05" in versions.chunks[0].title
    assert routing.plan(a, row("candidates", [1]), by_doc, HEADS).style == "candidates"
    assert routing.plan(a, row("insufficient"), by_doc, HEADS).route == "insufficient"
    assert routing.plan(a, None, by_doc, HEADS).route == "unchecked"


def test_route_styles_add_their_rules_to_the_plain_prompt():
    assert routing.CANDIDATES.build("q", [ctx("a#0")], routing.load_config().answering)[
        "system"
    ].endswith(routing.CANDIDATES_RULES)
    assert routing.VERSIONS.name != routing.CANDIDATES.name


def test_routes_not_switched_on_keep_the_plain_answer():
    by_doc = {"a": [chunk("a#0"), chunk("a#1")]}
    a = answer("a#0")
    row = routing.S2Row(question_id="q", verdict="partial", blocks=[1])
    off = routing.switched(routing.plan(a, row, by_doc, HEADS), routing.ADOPTED)
    assert off.style == "" and off.route == "partial (off)"
    row = routing.S2Row(question_id="q", verdict="candidates", blocks=[1])
    assert routing.switched(routing.plan(a, row, by_doc, HEADS), routing.ADOPTED).style
