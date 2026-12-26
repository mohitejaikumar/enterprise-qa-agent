import asyncio
import json
from types import SimpleNamespace

import pytest

from enterprise_qa.answering import NO_ANSWER, Budget
from enterprise_qa.chunking import Chunk
from enterprise_qa.config import load_config
from enterprise_qa.events import AnswerEvent, Done, ErrorEvent, QuotesEvent, RouteEvent, Sources
from enterprise_qa.pipeline import Holdback, Pipeline, quote_groups
from enterprise_qa.schemas import Citation, Sentence
from enterprise_qa.spend import Ledger

CHUNKS = {
    "a#0": Chunk(chunk_id="a#0", doc_id="a", title="Login outage", text="We rolled back v2.3.",
                 tokens=10),
    "b#0": Chunk(chunk_id="b#0", doc_id="b", title="Billing", text="Invoices go out monthly.",
                 tokens=10),
}  # fmt: skip
HEADS = {"a": "Source: Slack | Author: maya | Date: 2025-12-23", "b": "Source: Jira"}


def message(text: str, stop: str = "end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        stop_reason=stop,
        stop_details=None,
    )


CANDIDATES_PROMPT = "Do not\n  pick one"


class FakeStream:
    def __init__(self, pieces, delay=0.0):
        self.pieces, self.sent = pieces, []
        self.delay = delay  # seconds before each piece: a slow stream
        self.text_stream = self._pieces()

    async def _pieces(self):
        for piece in self.pieces:
            await asyncio.sleep(self.delay)
            self.sent.append(piece)
            yield piece

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def get_final_message(self):
        return message("".join(self.pieces))

    @property
    def current_message_snapshot(self):
        return message("".join(self.sent), stop=None)


class FakeClient:
    """S2 and quote calls go to create(); both answers to stream(), told apart by prompt."""

    def __init__(self, verdict, pieces, quotes, candidate_pieces=None, slow_plain=False):
        self.verdict, self.pieces, self.quotes = verdict, pieces, quotes
        self.candidate_pieces = candidate_pieces if candidate_pieces is not None else pieces
        self.slow_plain = 0.02 if slow_plain else 0.0
        self.streams: dict[str, FakeStream] = {}
        self.messages = self

    async def create(self, **request):
        if "verdict" in json.dumps(request["output_config"]):
            return message(json.dumps({"verdict": self.verdict, "blocks": [1], "note": "n"}))
        return message(json.dumps({"quotes": self.quotes}))

    def stream(self, **request):
        if CANDIDATES_PROMPT in request["system"]:
            self.streams["candidates"] = FakeStream(self.candidate_pieces)
            return self.streams["candidates"]
        self.streams["plain"] = FakeStream(self.pieces, self.slow_plain)
        return self.streams["plain"]


async def found(_):
    return ["a#0", "b#0"], {"embed": 1.0, "total": 5.0}, 0


class Run:
    """The pipeline with fakes; ask() returns the list of events."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def ask(self, question, tag=""):
        async def collect():
            return [event async for event in self.pipeline.ask(question, tag)]

        return asyncio.run(collect())


def pipeline(tmp_path, client, search=None):
    config = load_config()
    settings = config.answering
    ledger = Ledger(tmp_path / "spend.jsonl", {"anthropic": 1.0})
    budget = Budget(ledger, settings.model, config.prices[settings.model], run="test")
    pipe = Pipeline(search or found, CHUNKS, HEADS, client, settings, budget,
                    tmp_path / "log.jsonl")  # fmt: skip
    return Run(pipe)


def test_events_come_in_order_with_verified_quotes(tmp_path):
    quotes = [{"sentence": 1, "block": 1, "quote": "rolled back v2.3"}]
    client = FakeClient("sufficient", ["We rolled ", "back v2.3 [1]."], quotes)
    events = list(pipeline(tmp_path, client).ask("How was the outage fixed?", tag="t"))
    kinds = [e.kind for e in events]
    assert kinds == ["sources", "route", "token", "token", "answer", "quotes", "done"]
    sources, route, answer, found, done = (events[0], events[1], events[4], events[5],
                                           events[6])  # fmt: skip
    assert isinstance(sources, Sources) and sources.blocks[0].source == "Slack"
    assert isinstance(route, RouteEvent) and route.style == "plain"
    assert isinstance(answer, AnswerEvent) and answer.sentences[0].blocks == [1]
    assert isinstance(found, QuotesEvent) and found.quotes[0].verified
    assert isinstance(done, Done) and done.tag == "t" and done.usd > 0
    assert set(done.ms) >= {"embed", "retrieve", "s2", "answer", "quotes"}
    assert done.ttft_ms <= done.answer_ms <= done.total_ms
    logged = Done.model_validate_json((tmp_path / "log.jsonl").read_text())
    assert logged.request_id == done.request_id


def test_candidates_verdict_shows_the_candidates_answer(tmp_path):
    client = FakeClient("candidates", ["Acme [1]."], [], candidate_pieces=["Two fit [1][2]."])
    events = list(pipeline(tmp_path, client).ask("Which customer?"))
    assert events[1].style == "candidates"
    assert "".join(e.text for e in events if e.kind == "token") == "Two fit [1][2]."
    quotes = next(e for e in events if isinstance(e, QuotesEvent)).quotes
    assert [(q.block, q.verified) for q in quotes] == [(1, False), (2, False)]


def test_both_answers_start_and_the_unchosen_one_is_cancelled_but_paid(tmp_path):
    plain = [f"word{i} " for i in range(50)]
    client = FakeClient("candidates", plain, [], candidate_pieces=["Two fit [1][2]."],
                        slow_plain=True)  # fmt: skip
    events = list(pipeline(tmp_path, client).ask("Which customer?"))
    assert set(client.streams) == {"plain", "candidates"}
    assert len(client.streams["plain"].sent) < len(plain)  # stopped early
    assert "word" not in "".join(e.text for e in events if e.kind == "token")
    rows = [json.loads(line) for line in (tmp_path / "spend.jsonl").read_text().splitlines()]
    assert len(rows) == 4  # S2, both answers and one quote call
    assert events[-1].usd == pytest.approx(sum(r["usd"] for r in rows))


def test_an_abstention_streams_no_tokens_and_skips_quotes(tmp_path):
    client = FakeClient("insufficient", ["ANSWER_", "NOT_IN", "_CONTEXT"], [])
    events = list(pipeline(tmp_path, client).ask("Who won the 1998 cup?"))
    assert [e.kind for e in events] == ["sources", "route", "answer", "done"]
    assert events[2].abstained and not events[2].sentences
    assert events[3].ttft_ms is not None


def test_a_failed_search_still_ends_with_done(tmp_path):
    async def broken(_):
        raise RuntimeError("Voyage 503: unavailable")

    events = list(pipeline(tmp_path, FakeClient("sufficient", [], []), broken).ask("Anything?"))
    assert [e.kind for e in events] == ["error", "done"]
    assert isinstance(events[0], ErrorEvent) and events[0].stage == "retrieve"
    assert "Voyage 503" in events[1].error


def test_pipeline_passes_the_user_only_when_given(tmp_path):
    seen = []

    async def search(question, user=None):
        seen.append(user)
        return ["a#0"], {"total": 1.0}, 0

    run = pipeline(tmp_path, FakeClient("sufficient", ["We rolled back [1]."], []), search)
    run.ask("How was the outage fixed?")

    async def with_user():
        return [e async for e in run.pipeline.ask("How?", user="ben-carter")]

    asyncio.run(with_user())
    assert seen == [None, "ben-carter"]


def test_holdback_hides_only_the_abstention_string():
    hold = Holdback()
    assert hold.feed("ANSWER_NOT") == ""
    assert hold.feed("_IN_CONTEXT") == ""
    other = Holdback()
    assert other.feed("AN") == ""
    assert other.feed("d then") == "ANd then"
    assert other.feed(" more") == " more"
    assert NO_ANSWER == "ANSWER_NOT_IN_CONTEXT"


@pytest.mark.parametrize(
    ("counts", "groups"),
    [
        ([1, 1, 1], [(0, 3)]),
        ([5, 4, 3], [(0, 1), (1, 3)]),
        ([0, 12, 1], [(0, 2), (2, 3)]),
        ([0, 0], []),
    ],
)
def test_quote_groups_cap_citations_per_call(counts, groups):
    sentences = [Sentence(text="s", citations=[Citation(chunk_id="a#0")] * n) for n in counts]
    assert quote_groups(sentences) == groups
