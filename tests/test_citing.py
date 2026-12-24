import json

import pytest

from enterprise_qa import answering, citing
from enterprise_qa.config import Answering
from enterprise_qa.schemas import Answer, Citation, ContextChunk, Sentence

CONTEXT = [
    ContextChunk(chunk_id="a#0", doc_id="a", title="A", text="Rollback is manual, said Jake."),
    ContextChunk(chunk_id="b#0", doc_id="b", title="B", text="The window is on Sundays."),
]
SETTINGS = Answering(model="m", effort="low", top_k=5, max_output_tokens=100)


def answer(*sentences: Sentence, abstained: bool = False) -> Answer:
    return Answer(
        question_id="q", sentences=list(sentences), abstained=abstained, context=CONTEXT,
        model="m", input_tokens=0, output_tokens=0, usd=0.0, latency_ms=0.0,
    )  # fmt: skip


def cite(chunk: str, quote: str | None) -> Citation:
    return Citation(chunk_id=chunk, quote=quote)


def test_quote_must_be_word_for_word_in_the_cited_chunk():
    chunks = {c.chunk_id: c.text for c in CONTEXT}
    assert citing.quote_ok(cite("a#0", "Rollback is manual"), chunks)
    assert not citing.quote_ok(cite("a#0", "rollback is manual"), chunks)  # case matters
    assert not citing.quote_ok(cite("b#0", "Rollback is manual"), chunks)  # wrong chunk
    assert not citing.quote_ok(cite("a#0", "  "), chunks)
    assert not citing.quote_ok(cite("x#0", "Rollback"), chunks)


def test_failed_quotes_drop_the_citation_then_the_sentence():
    both = Sentence(text="Manual, on Sundays.", citations=[
        cite("a#0", "Rollback is manual"), cite("b#0", "on Mondays")])  # fmt: skip
    bad = Sentence(text="Priya said so.", citations=[cite("a#0", "said Priya")])
    lead_in = Sentence(text="In short:")
    out = citing.drop_failed_quotes(answer(both, bad, lead_in))
    assert [s.text for s in out.sentences] == ["Manual, on Sundays.", "In short:"]
    assert [c.chunk_id for c in out.sentences[0].citations] == ["a#0"]
    assert not out.abstained


def test_an_answer_left_empty_becomes_an_abstention():
    bad = Sentence(text="Priya said so.", citations=[cite("a#0", "said Priya")])
    assert citing.drop_failed_quotes(answer(bad)).abstained
    assert citing.drop_unsupported(answer(bad), ["unsupported"]).abstained


def test_verifier_drops_only_unsupported_sentences():
    s = [Sentence(text=t) for t in ("one", "two", "three")]
    out = citing.drop_unsupported(answer(*s), ["supported", "unsupported", "partial"])
    assert [x.text for x in out.sentences] == ["one", "three"]


def test_verdicts_must_cover_every_sentence():
    reply = json.dumps({"verdicts": [{"sentence": 1, "verdict": "supported"}]})
    assert citing.read_verdicts(reply, 1) == ["supported"]
    with pytest.raises(ValueError, match="no verdict"):
        citing.read_verdicts(reply, 2)


def test_verifier_sees_only_cited_blocks_under_their_context_numbers():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    request = citing.verify_request(answer(s, Sentence(text="Done.")), "m", "low")
    content = request["messages"][0]["content"]
    assert '<block number="2">' in content and '<block number="1">' not in content
    assert "S1 (cites: 2): On Sundays." in content and "S2 (cites: none): Done." in content


def test_flag_scores_count_only_claims():
    a = answer(*(Sentence(text=t) for t in ("x", "y", "z")))
    judged = {"q": {"sentences": [
        {"id": "S1", "verdict": "unsupported"}, {"id": "S2", "verdict": "supported"},
        {"id": "S3", "verdict": "no_claim"}]}}  # fmt: skip
    scores = citing.flag_scores({"q": a}, judged, {"q": {1, 2, 3}})
    assert scores == {"flagged": 2, "judge_unsupported": 1, "precision": 0.5, "recall": 1.0}


def test_quotes_reply_maps_blocks_to_chunks_and_reads_the_abstention():
    reply = json.dumps({"status": "answered", "sentences": [
        {"text": "Manual [1].", "citations": [{"block": 1, "quote": "Rollback is manual"}]},
        {"text": "Odd.", "citations": [{"block": 9, "quote": "x"}]}]})  # fmt: skip
    sentences, abstained = answering.parse_quotes_reply(reply, CONTEXT)
    assert not abstained
    assert sentences[0].text == "Manual." and sentences[0].citations[0].chunk_id == "a#0"
    assert sentences[1].citations[0].chunk_id == f"{answering.UNKNOWN_BLOCK}9"
    none = json.dumps({"status": answering.NO_ANSWER, "sentences": []})
    assert answering.parse_quotes_reply(none, CONTEXT) == ([], True)
    with pytest.raises(ValueError, match="not JSON"):
        answering.parse_quotes_reply("Rollback is manual.", CONTEXT)


def test_quotes_request_keeps_the_blocks_and_adds_the_schema():
    request = answering.build_quotes_request("Who?", CONTEXT, SETTINGS)
    plain = answering.build_request("Who?", CONTEXT, SETTINGS)
    assert request["messages"] == plain["messages"]
    assert request["output_config"]["format"]["schema"] is answering.QUOTES_SCHEMA
    assert request["output_config"]["effort"] == "low"


def test_attach_keeps_the_text_and_gives_each_citation_its_quotes():
    s1 = Sentence(text="Manual, on Sundays.", citations=[cite("a#0", None), cite("b#0", None)])
    s2 = Sentence(text="In short:")
    found = [
        citing.FoundQuote(sentence=1, block=1, quote="Rollback is manual"),
        citing.FoundQuote(sentence=1, block=1, quote="said Jake"),
        citing.FoundQuote(sentence=2, block=2, quote="on Sundays"),  # s2 cites nothing: ignored
    ]
    out = citing.attach_quotes(answer(s1, s2), found)
    assert [s.text for s in out.sentences] == ["Manual, on Sundays.", "In short:"]
    assert [(c.chunk_id, c.quote) for c in out.sentences[0].citations] == [
        ("a#0", "Rollback is manual"), ("a#0", "said Jake"), ("b#0", ""),
    ]  # fmt: skip
    assert out.sentences[1].citations == []
    assert citing.failed_quote_sentences(out) == {1}  # b#0 has no quote, so no snippet


def test_attach_request_shows_cited_blocks_and_asks_for_quotes():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    request = citing.attach_request(answer(s), "m", "low")
    assert request["system"] == citing.ATTACH_PROMPT
    assert request["output_config"]["format"]["schema"] == citing.ATTACH_SCHEMA
    content = request["messages"][0]["content"]
    assert '<block number="2">' in content and "S1 (cites: 2): On Sundays." in content
    reply = json.dumps({"quotes": [{"sentence": 1, "block": 2, "quote": "on Sundays"}]})
    assert citing.read_quotes(reply) == [citing.FoundQuote(sentence=1, block=2, quote="on Sundays")]


def test_rows_keep_the_last_try_per_question(tmp_path):
    path = tmp_path / "x.quotes.jsonl"
    rows = [citing.Quotes(question_id="q", error="boom"), citing.Quotes(question_id="q")]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    assert citing.read_rows(path, citing.Quotes)["q"].error == ""


def test_a_contradicted_condition_turns_the_answer_into_an_abstention():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    met = citing.Condition(condition="in Europe", status="met", evidence="eu-west-1")
    gone = citing.Condition(condition="in the morning", status="contradicted", evidence="17:22")
    unsaid = citing.Condition(condition="in March", status="not_stated", evidence="")
    assert citing.decline_on_contradiction(answer(s), [met, unsaid]) == answer(s)
    out = citing.decline_on_contradiction(answer(s), [met, gone])
    assert out.abstained and out.sentences == [] and "17:22" in out.raw


def test_conditions_request_shows_question_answer_and_cited_blocks():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    request = citing.conditions_request(answer(s), "When is the window?", "m", "low")
    content = request["messages"][0]["content"]
    assert content.startswith("Question: When is the window?")
    assert "On Sundays." in content and '<block number="2">' in content
    assert request["output_config"]["format"]["schema"] == citing.CONDITIONS_SCHEMA


def test_only_insufficient_context_declines():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    for verdict in ("sufficient", "partial", "conflicting"):
        row = citing.Sufficiency(question_id="q", verdict=verdict)
        assert citing.decline_when_insufficient(answer(s), row) == answer(s)
    row = citing.Sufficiency(question_id="q", verdict="insufficient", note="another tenant")
    out = citing.decline_when_insufficient(answer(s), row)
    assert out.abstained and out.sentences == [] and "another tenant" in out.raw


def test_sufficiency_request_shows_every_block_and_no_answer():
    s = Sentence(text="On Sundays.", citations=[cite("b#0", None)])
    content = citing.sufficiency_request(answer(s), "When?", "m", "low")["messages"][0]["content"]
    assert '<block number="1">' in content and '<block number="2">' in content
    assert "On Sundays." not in content and content.endswith("Question: When?")


def test_a_rerun_calls_again_when_the_answer_changed(tmp_path, capsys):
    a = answer(Sentence(text="Refunds take 30 days.", citations=[cite("c1", None)]))
    path = tmp_path / "answers.jsonl"
    path.write_text(a.model_dump_json() + "\n")
    out = tmp_path / "rows.jsonl"

    def build(ans, model, effort):
        return citing.schema_request(model, effort, "s", {"type": "object"}, "x")

    def run():
        citing.call_all("k", path, out, citing.CallRow, build, lambda r, ans: {}, 1, True)
        return capsys.readouterr().out.split(" of ")[0]

    same = citing.CallRow(question_id=a.question_id, answer_hash=citing.content_hash(a))
    out.write_text(same.model_dump_json() + "\n")
    assert run() == "0"
    out.write_text(same.model_copy(update={"answer_hash": "stale"}).model_dump_json() + "\n")
    assert run() == "1"
    out.write_text(citing.CallRow(question_id=a.question_id).model_dump_json() + "\n")
    assert run() == "0"  # rows from before the hash are trusted
