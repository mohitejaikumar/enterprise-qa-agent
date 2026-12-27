import json
import threading

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from enterprise_qa import answering
from enterprise_qa.answering import NO_ANSWER, UNKNOWN_BLOCK, Budget, Failure
from enterprise_qa.chunking import Chunk
from enterprise_qa.config import Answering, Price
from enterprise_qa.schemas import Answer, ContextChunk, Question, Retrieval
from enterprise_qa.spend import Ledger, SpendCapExceeded

SETTINGS = Answering(model="m", effort="low", top_k=2, max_output_tokens=1_000)
PRICE = Price(provider="anthropic", input=1.0, output=1.0)
CHUNKS = [
    ContextChunk(chunk_id=f"d{n}", doc_id=f"d{n}", title=f"Title {n}", text=f"Text {n}")
    for n in (1, 2, 3)
]


def make_question(n: int) -> Question:
    return Question(
        question_id=f"q{n}", question_type="constrained", sources=("hubspot",),
        question=f"What is the quota {n}?", gold_doc_ids=("GOLD-ID",),
        gold_answer="GOLD-ANSWER", answer_facts=("GOLD-FACT",),
    )  # fmt: skip


def reply(text: str, stop_reason: str = "end_turn", **extra) -> Message:
    return Message.model_validate(
        {
            "id": "msg", "type": "message", "role": "assistant", "model": "m",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 50}, **extra,
        }
    )  # fmt: skip


def status_error(kind, status: int, headers=None):
    request = httpx2.Request("POST", "http://test")
    response = httpx2.Response(status, headers=headers, request=request)
    return kind("turned away", response=response, body=None)


class FakeClient:
    """Plays back outcomes in order, repeating the last one."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def budget(tmp_path):
    return Budget(Ledger(tmp_path / "spend.jsonl", {"anthropic": 1.0}), "m", PRICE, run="r")


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(answering.time, "sleep", waits.append)
    return waits


def ask(client, budget, chunks=CHUNKS):
    return answering.answer_question(client, make_question(1), chunks, SETTINGS, budget)


def run_all(client, budget, path, n=3, workers=1):
    questions = [make_question(i) for i in range(n)]
    contexts = {q.question_id: CHUNKS for q in questions}
    answering.answer_all(client, questions, contexts, SETTINGS, budget, path, workers)


def parsed(text: str) -> list[tuple[str, list[str]]]:
    sentences, _ = answering.parse_reply(text, CHUNKS)
    return [(s.text, [c.chunk_id for c in s.citations]) for s in sentences]


# --- Prompt ---


def test_prompt_numbers_the_blocks_and_holds_no_labels(budget):
    client = FakeClient(reply("Yes [1]."))
    ask(client, budget)
    sent = json.dumps(client.requests[0])
    assert '<block number=\\"1\\">\\nTitle: Title 1\\n\\nText 1\\n</block>' in sent
    assert "What is the quota 1?" in sent
    for label in ("GOLD", "constrained", "hubspot", "q1", "d1"):
        assert label not in sent
    assert not {"temperature", "top_p", "top_k"} & client.requests[0].keys()


# --- Reply parsing ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A is 4 [1]. B is 5 [2][3].", [("A is 4.", ["d1"]), ("B is 5.", ["d2", "d3"])]),
        ("A is 4. [1] B is 5. [2]", [("A is 4.", ["d1"]), ("B is 5.", ["d2"])]),
        ("All agree [1, 3].", [("All agree.", ["d1", "d3"])]),
        ("All agree [1-3].", [("All agree.", ["d1", "d2", "d3"])]),
        ("All agree [1], [2].", [("All agree.", ["d1", "d2"])]),
        ("A [1] and again A [1].", [("A and again A.", ["d1"])]),
        ("Run it [1]. kubectl works [2].", [("Run it.", ["d1"]), ("kubectl works.", ["d2"])]),
        ("It failed.\n[2]", [("It failed.", ["d2"])]),
        ("**Done.** Next [1].", [("**Done.**", []), ("Next.", ["d1"])]),
    ],
)
def test_markers_become_citations_of_their_own_sentence(text, expected):
    assert parsed(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Use a cache, e.g. Redis or i.e. Valkey, in v1.2 at 99.5% load",
        "See https://x.io/a.b?c=1. then retry",
        "Dr. Smith and J. Doe met on Jan. 5 about ticket No. 7",
        "Run `stop. Then start [1]` twice",
        "| Plan. Pro | 4.5 |",
    ],
)
def test_text_that_is_not_a_boundary_stays_in_one_sentence(text):
    assert parsed(f"{text} [1]") == [(text, ["d1"])]


def test_lists_tables_and_code_blocks():
    text = "Steps:\n- Stop it. Wait. [1]\n2. Start it [2].\n\n|a|b|\n|---|---|\n|x. Y|z [3]|\n"
    text += "```\nx = a[1]. B\n\ny\n```\n[2]"
    assert parsed(text) == [
        ("Steps:", []),
        ("Stop it.", []),
        ("Wait.", ["d1"]),
        ("2. Start it.", ["d2"]),
        ("|a|b|", []),
        ("|x. Y|z|", ["d3"]),
        ("```\nx = a[1]. B\n\ny\n```", ["d2"]),
    ]


def test_unclosed_code_block_is_kept():
    assert parsed("Run [1]:\n```\nmake") == [("Run:", ["d1"]), ("```\nmake", [])]


def test_cited_number_that_was_never_shown_is_kept_as_unknown():
    assert parsed("A [0]. B [2][9].") == [
        ("A.", [f"{UNKNOWN_BLOCK}0"]),
        ("B.", ["d2", f"{UNKNOWN_BLOCK}9"]),
    ]


@pytest.mark.parametrize("text", [NO_ANSWER, f" {NO_ANSWER}.\n", f"**{NO_ANSWER}**"])
def test_abstention_marker_alone(text):
    assert answering.parse_reply(text, CHUNKS) == ([], True)


def test_abstention_keeps_any_extra_text_and_prose_is_not_an_abstention():
    sentences, abstained = answering.parse_reply(f"{NO_ANSWER}\nBlock 2 is close [2].", CHUNKS)
    assert abstained
    assert [s.text for s in sentences] == ["Block 2 is close."]
    assert not answering.parse_reply("I do not know.", CHUNKS)[1]


# --- One question ---


def test_answer_records_context_usage_and_cost(budget):
    answer = ask(FakeClient(reply("A is 4 [2].")), budget)
    assert isinstance(answer, Answer)
    assert answer.context == CHUNKS
    assert answer.raw == "A is 4 [2]."
    assert (answer.input_tokens, answer.output_tokens) == (100, 50)
    assert answer.usd == pytest.approx(150 / 1e6)
    assert budget.ledger.spent("anthropic") == pytest.approx(answer.usd)


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (reply("A is", "max_tokens"), "max_tokens"),
        (reply(NO_ANSWER, "refusal"), "refusal"),
        (reply("  "), "empty_reply"),
    ],
)
def test_unusable_reply_is_a_paid_failure(budget, message, reason):
    result = ask(FakeClient(message), budget)
    assert isinstance(result, Failure)
    assert result.reason == reason
    assert budget.ledger.spent("anthropic") == pytest.approx(result.usd) == pytest.approx(150 / 1e6)


def test_refusal_keeps_its_category(budget):
    details = {"type": "refusal", "category": "cyber", "explanation": None}
    result = ask(FakeClient(reply("", "refusal", stop_details=details)), budget)
    assert result.detail == "cyber"


def test_call_turned_away_by_the_api_is_retried(budget, no_sleep):
    limited = status_error(anthropic.RateLimitError, 429, {"retry-after": "7"})
    client = FakeClient(limited, reply("Yes [1]."))
    assert isinstance(ask(client, budget), Answer)
    assert no_sleep == [7.0]


def test_rejected_call_frees_its_reservation_and_a_lost_one_does_not(budget, no_sleep):
    bad = ask(FakeClient(status_error(anthropic.BadRequestError, 400)), budget)
    assert (bad.reason, bad.usd, budget._reserved) == ("BadRequestError", 0, 0)

    client = FakeClient(anthropic.APITimeoutError(httpx2.Request("POST", "http://test")))
    assert ask(client, budget).reason == "APITimeoutError"
    assert len(client.requests) == 1
    assert budget._reserved > 0


def test_prompt_above_the_priced_size_is_never_sent(budget):
    client = FakeClient(reply("Yes [1]."))
    huge = CHUNKS[0].model_copy(update={"text": "x" * answering.MAX_PROMPT_TOKENS})
    assert ask(client, budget, [huge]).reason == "prompt_too_large"
    assert client.requests == []


# --- Whole run ---


def test_rerun_retries_failures_and_never_repeats_a_paid_answer(budget, tmp_path):
    path = tmp_path / "answers" / "a.jsonl"
    client = FakeClient(reply("A [1]."), reply("A", "max_tokens"), reply(NO_ANSWER))
    run_all(client, budget, path)
    assert answering.read_jsonl(path, Answer).keys() == {"q0", "q2"}
    assert answering.read_jsonl(answering.failures_path(path), Failure).keys() == {"q1"}
    summary = answering.format_summary([make_question(i) for i in range(4)], path)
    assert "answered: 1\nabstained: 1 (0 with text)\nfailed: 1 {'max_tokens': 1}" in summary
    assert "not attempted: 1" in summary
    assert "tokens: 300 in, 150 out" in summary

    rerun = FakeClient(reply("B [1]."))
    run_all(rerun, budget, path)
    assert len(rerun.requests) == 1
    assert len(path.read_text().splitlines()) == 3
    assert answering.read_jsonl(answering.failures_path(path), Failure) == {}


def test_cap_counts_calls_in_flight(tmp_path):
    request = answering.build_request(make_question(0).question, CHUNKS, SETTINGS)
    worst = answering.worst_case_usd(request, PRICE)
    ledger = Ledger(tmp_path / "spend.jsonl", {"anthropic": 2.5 * worst})
    budget = Budget(ledger, "m", PRICE, run="r")

    # Both allowed calls wait here until a third one has been refused.
    refused = threading.Event()
    check = ledger.check

    def spy(provider, usd):
        try:
            check(provider, usd)
        except SpendCapExceeded:
            refused.set()
            raise

    ledger.check = spy

    class SlowClient(FakeClient):
        def create(self, **request):
            assert refused.wait(timeout=10)
            return super().create(**request)

    client, path = SlowClient(reply("A [1].")), tmp_path / "a.jsonl"
    with pytest.raises(SpendCapExceeded):
        run_all(client, budget, path, n=8, workers=4)
    assert len(client.requests) == 2
    assert len(answering.read_jsonl(path, Answer)) == 2  # paid replies are saved
    assert not answering.failures_path(path).read_text()


def test_output_path_changes_with_everything_that_shapes_an_answer(tmp_path, monkeypatch):
    def path(split="dev", ids=("a", "b", "c"), latency=None, **settings):
        run = {"q": Retrieval(question_id="q", doc_ids=list(ids), latency_ms=latency)}
        changed = SETTINGS.model_copy(update=settings)
        return answering.output_path(tmp_path, "bm25", split, run, changed)

    base = path()
    assert path(latency=5.0) == base
    assert path(ids=("a", "b", "z")) == base  # beyond k, so never shown
    variants = {
        base,
        path(split="test"),
        path(ids=("b", "a", "c")),
        path(model="n"),
        path(effort="high"),
        path(top_k=3),
        path(max_output_tokens=5),
    }
    monkeypatch.setattr(answering, "SYSTEM_PROMPT", "another prompt")
    assert len(variants | {path()}) == 8


def test_choose_questions_stays_inside_the_split(tmp_path):
    questions = [make_question(i) for i in range(4)]
    chosen = answering.choose_questions(questions, ["q0", "q2", "q3"], 2, None)
    assert [q.question_id for q in chosen] == ["q0", "q2"]
    ids = tmp_path / "ids.txt"
    ids.write_text("q3\n")
    assert answering.choose_questions(questions, ["q0", "q3"], None, ids) == [questions[3]]
    with pytest.raises(SystemExit, match="1 ids"):
        answering.choose_questions(questions, ["q0"], None, ids)


def test_saved_answers_survive_unusual_line_separators(budget, tmp_path):
    chunks = [CHUNKS[0].model_copy(update={"text": "one\u2028two\x85three"}), *CHUNKS[1:]]
    answer = ask(FakeClient(reply("A is 4 [1].")), budget, chunks)
    path = tmp_path / "answers.jsonl"
    path.write_text(answer.model_dump_json() + "\n")
    assert answering.read_jsonl(path, Answer) == {"q1": answer}


# --- Chunk contexts (Phase 3) ---


def _chunk(id_: str, doc: str, tokens: int) -> Chunk:
    return Chunk(chunk_id=id_, doc_id=doc, title=f"T {doc}", text=f"text of {id_}", tokens=tokens)


def test_chunk_contexts_keep_rank_order_within_the_budget():
    chunks = {
        c.chunk_id: c
        for c in (_chunk("a", "d1", 300), _chunk("b", "d2", 300), _chunk("c", "d1", 300))
    }
    contexts = answering.chunk_contexts({"q": ["b", "a", "c"]}, chunks, budget=600)
    assert [c.chunk_id for c in contexts["q"]] == ["b", "a"]
    assert contexts["q"][0].doc_id == "d2" and contexts["q"][0].title == "T d2"


def test_chunk_contexts_reject_a_chunk_outside_the_set():
    with pytest.raises(ValueError, match="not in the chunk set"):
        answering.chunk_contexts({"q": ["missing"]}, {}, budget=600)


def test_chunk_output_path_changes_with_the_chunks_shown(tmp_path):
    settings = Answering(model="m", effort="low", top_k=5, max_output_tokens=100)
    one = {"q": [ContextChunk(chunk_id="a", doc_id="d", title="t", text="x")]}
    two = {"q": [ContextChunk(chunk_id="b", doc_id="d", title="t", text="x")]}
    first = answering.chunk_output_path(tmp_path, "run", "dev", one, settings, 5_000)
    assert first != answering.chunk_output_path(tmp_path, "run", "dev", two, settings, 5_000)
    assert "-b5000-" in first.name


def test_quotes_infer_request_extends_quotes_full() -> None:
    settings = Answering(model="m", effort="low", top_k=5, max_output_tokens=1_000)
    chunks = [ContextChunk(chunk_id="a#0", doc_id="a", title="t", text="x")]
    full = answering.build_quotes_full_request("q?", chunks, settings)
    infer = answering.build_quotes_infer_request("q?", chunks, settings)
    assert infer["system"] == full["system"] + answering.QUOTES_INFER_RULES
    assert infer["max_tokens"] == full["max_tokens"]
    assert infer["output_config"] == full["output_config"]
    assert answering.STYLES["quotes-infer"].parse is answering.parse_quotes_reply


def test_hide_evidence_removes_only_that_questions_gold_chunks():
    from enterprise_qa.chunking import Chunk

    def chunk(chunk_id: str) -> Chunk:
        doc = chunk_id.split("#")[0]
        return Chunk.model_construct(chunk_id=chunk_id, doc_id=doc, title="t", text="x")

    chunks = {c: chunk(c) for c in ("g#0", "g#1", "o#0")}
    rankings = {"q1": ["g#0", "o#0", "g#1"], "q2": ["g#0", "o#0"]}
    out = answering.hide_evidence(rankings, chunks, {"q1": ("g",)})
    assert out == {"q1": ["o#0"], "q2": ["g#0", "o#0"]}


def test_match_request_adds_the_near_match_rule_to_the_plain_prompt():
    chunk = ContextChunk(chunk_id="c", doc_id="d", title="t", text="x")
    settings = Answering(model="m", effort="low", top_k=5, max_output_tokens=100)
    plain = answering.build_request("q", [chunk], settings)
    match = answering.STYLES["markers-match"].build("q", [chunk], settings)
    assert match["system"] == answering.SYSTEM_PROMPT + answering.MATCH_RULES
    assert match["messages"] == plain["messages"]


def test_strict_match_request_sends_near_matches_to_the_marker():
    chunk = ContextChunk(chunk_id="c", doc_id="d", title="t", text="x")
    settings = Answering(model="m", effort="low", top_k=5, max_output_tokens=100)
    strict = answering.STYLES["markers-strict"].build("q", [chunk], settings)
    assert strict["system"] == answering.SYSTEM_PROMPT + answering.STRICT_MATCH_RULES
    assert "closest match" not in strict["system"] and NO_ANSWER in answering.STRICT_MATCH_RULES


def test_with_metadata_puts_the_header_after_the_title() -> None:
    from enterprise_qa.answering import ContextChunk, build_request, with_metadata

    chunk = ContextChunk(chunk_id="d#0", doc_id="d", title="Renewal", text="Burst 2x.")
    shown = with_metadata({"q": [chunk]}, {"d": "Source: Gmail | Date: 2026-09-04"})["q"]
    assert shown[0].text == chunk.text and shown[0].chunk_id == chunk.chunk_id
    from enterprise_qa.config import load_config

    request = build_request("q?", shown, load_config().answering)
    assert (
        "Title: Renewal\nSource: Gmail | Date: 2026-09-04\n\nBurst 2x."
        in request["messages"][0]["content"]
    )


def test_model_override_needs_a_price() -> None:
    import pytest

    from enterprise_qa.answering import main

    with pytest.raises(SystemExit, match="no price for claude-nonexistent"):
        main(["runs.jsonl", "--model", "claude-nonexistent", "--dry-run"])


def test_commit_request_adds_the_commit_rule_to_the_plain_prompt() -> None:
    chunk = ContextChunk(chunk_id="c", doc_id="d", title="t", text="x")
    settings = Answering(model="m", effort="low", top_k=5, max_output_tokens=100)
    plain = answering.build_request("q", [chunk], settings)
    commit = answering.STYLES["markers-commit"].build("q", [chunk], settings)
    assert commit["system"] == answering.SYSTEM_PROMPT + answering.COMMIT_RULES
    assert commit["messages"] == plain["messages"]
