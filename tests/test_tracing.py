"""Tracing (tracing.py): the span tree of one request, with every paid API faked, for $0."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from test_pipeline import FakeClient, pipeline

from enterprise_qa import tracing
from enterprise_qa.retrieve import AsyncRetriever

QUOTES = [{"sentence": 1, "block": 1, "quote": "rolled back v2.3"}]
PIECES = ["We rolled ", "back v2.3 [1]."]


@pytest.fixture
def spans():
    """Tracing on, into memory; off again after the test."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use_provider(provider)
    yield exporter
    tracing.use_provider(None)


def by_name(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


def one(exporter, name):
    found = by_name(exporter, name)
    assert len(found) == 1, (name, [s.name for s in exporter.get_finished_spans()])
    return found[0]


def asked(run, parent_name="request"):
    """One question under a parent span, as FastAPI's server span would be."""
    tracer = tracing._provider.get_tracer("test") if tracing.enabled() else None
    if tracer is None:
        return run.ask("How was the outage fixed?", tag="t")
    with tracer.start_as_current_span(parent_name):
        return run.ask("How was the outage fixed?", tag="t")


def test_one_request_is_one_trace_with_a_span_per_stage(tmp_path, spans):
    events = asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    done = events[-1]
    request, root = one(spans, "request"), one(spans, "qa.ask")
    assert root.parent.span_id == request.context.span_id
    assert {s.context.trace_id for s in spans.get_finished_spans()} == {root.context.trace_id}
    assert done.trace_id == format(root.context.trace_id, "032x")
    for name in ("qa.retrieve", "qa.context", "qa.quotes"):
        assert one(spans, name).parent.span_id == root.context.span_id
    chats = by_name(spans, "chat claude-haiku-5-5")
    calls = sorted(s.attributes["qa.call"] for s in chats)
    assert calls == ["answer", "answer", "quotes", "s2"]
    quotes = next(s for s in chats if s.attributes["qa.call"] == "quotes")
    assert quotes.parent.span_id == one(spans, "qa.quotes").context.span_id
    assert root.attributes["qa.verdict"] == "sufficient"
    assert root.attributes["qa.style"] == "plain"


class SlowCheck(FakeClient):
    """S2 takes a moment, as the real one does, so the drafts start while it runs."""

    async def create(self, **request):
        if "verdict" in json.dumps(request["output_config"]):
            await asyncio.sleep(0.05)
        return await super().create(**request)

    def stream(self, **request):
        stream = super().stream(**request)
        if stream is self.streams.get("plain"):
            stream.delay = 0.2  # still streaming when S2 picks the candidates answer
        return stream


def test_s2_and_both_drafts_run_side_by_side_and_the_unchosen_is_marked(tmp_path, spans):
    asked(pipeline(tmp_path, SlowCheck("candidates", PIECES, QUOTES)))
    root = one(spans, "qa.ask")
    chats = by_name(spans, "chat claude-haiku-5-5")
    s2 = next(s for s in chats if s.attributes["qa.call"] == "s2")
    drafts = {
        s.attributes["qa.answer.style"]: s for s in chats if s.attributes["qa.call"] == "answer"
    }
    assert set(drafts) == {"plain", "candidates"}
    for s in (s2, *drafts.values()):
        assert s.parent.span_id == root.context.span_id
    for draft in drafts.values():  # started before S2 finished: concurrent, not after it
        assert draft.start_time < s2.end_time
    assert drafts["candidates"].attributes["qa.cancelled"] is False
    assert drafts["plain"].attributes["qa.cancelled"] is True
    assert drafts["plain"].status.status_code != StatusCode.ERROR


def test_llm_spans_carry_the_genai_attributes(tmp_path, spans):
    asked(pipeline(tmp_path, FakeClient("candidates", PIECES, QUOTES)))
    s2 = next(s for s in by_name(spans, "chat claude-haiku-5-5") if s.attributes["qa.call"] == "s2")
    a = s2.attributes
    assert a["gen_ai.operation.name"] == "chat" and a["gen_ai.provider.name"] == "anthropic"
    assert a["gen_ai.request.model"] == "claude-haiku-5-5"
    assert a["gen_ai.usage.input_tokens"] == 100 and a["gen_ai.usage.output_tokens"] == 10
    assert a["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert a["qa.s2.verdict"] == "candidates" and a["qa.usd"] > 0
    chosen = next(s for s in by_name(spans, "chat claude-haiku-5-5")
                  if s.attributes.get("qa.answer.style") == "candidates")  # fmt: skip
    assert chosen.attributes["gen_ai.response.time_to_first_chunk"] >= 0


def test_no_text_is_recorded_by_default(tmp_path, spans):
    asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    text = json.dumps([dict(s.attributes) for s in spans.get_finished_spans()], default=str)
    for words in ("outage", "rolled back", "Login", "Invoices"):
        assert words not in text


def test_the_trace_id_is_in_the_request_log_row(tmp_path, spans):
    done = asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))[-1]
    row = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert row["trace_id"] == done.trace_id
    assert row["trace_id"] == format(one(spans, "qa.ask").context.trace_id, "032x")


def test_a_failed_search_marks_its_spans_failed(tmp_path, spans):
    async def broken(_):
        raise RuntimeError("opensearch down")

    events = asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES), search=broken))
    assert [e.kind for e in events] == ["error", "done"]
    for name in ("qa.retrieve", "qa.ask"):
        assert one(spans, name).status.status_code == StatusCode.ERROR
    assert one(spans, "qa.retrieve").events[0].name == "exception"


def test_a_reader_who_leaves_still_closes_the_trace(tmp_path, spans):
    run = pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES))

    async def first_event_only():
        events = run.pipeline.ask("How was the outage fixed?")
        first = await anext(events)
        await events.aclose()
        return first

    assert asyncio.run(first_event_only()).kind == "sources"
    root = one(spans, "qa.ask")
    assert root.attributes["qa.abandoned"] is True and root.end_time is not None


def test_tracing_off_records_nothing_and_changes_no_event(tmp_path, spans):
    on = asked(pipeline(tmp_path / "on", FakeClient("sufficient", PIECES, QUOTES)))
    spans.clear()
    tracing.use_provider(None)
    off = asked(pipeline(tmp_path / "off", FakeClient("sufficient", PIECES, QUOTES)))
    assert spans.get_finished_spans() == ()
    assert off[-1].trace_id == "" and on[-1].trace_id != ""

    def comparable(events):
        out = []
        for e in events:
            d = e.model_dump()
            if e.kind == "done":
                d = {k: d[k] for k in ("verdict", "style", "abstained", "error", "usd")}
            out.append(d)
        return out

    assert comparable(on) == comparable(off)


def test_setup_is_off_when_the_config_says_so():
    tracing.use_provider(None)
    assert tracing.setup() is False and not tracing.enabled()
    with tracing.span("anything") as s:
        assert not s.is_recording()


# ---------------------------------------------------------------- the retriever's spans


class FakeResponse:
    def __init__(self, ids):
        self.ids = ids

    def raise_for_status(self):
        return None

    def json(self):
        return {"hits": {"hits": [{"_id": i} for i in self.ids]}}


def fake_retriever(scope=None):
    fast = AsyncRetriever.__new__(AsyncRetriever)
    chunk = SimpleNamespace(doc_id="d", titled="t")
    fast.chunks = {c: chunk for c in ("q1", "r1", "r2")}
    fast.heads = {"d": "Source: Slack"}
    fast.depth, fast.vector, fast.keyword = 300, "vec", "kw"
    fast.embed_model, fast.rerank_model = "voyage-4-lite", "rerank-3-lite"
    fast.scope = lambda user: scope
    fast.bodies = lambda text, vector, scope: ("kw", {"text": text}, {"text": text})

    async def post(path, json):
        return FakeResponse(["q1"] if json["text"] == "the question" else ["r1", "r2"])

    async def rewriter(question):
        return ["rewrite one"], 5.0, ""

    async def embed(text):
        return None

    async def rerank(question, texts):
        return [0.0, 1.0, 0.5][: len(texts)]

    fast.opensearch = SimpleNamespace(post=post)
    fast.rewriter, fast.embed, fast.rerank, fast.scorer = rewriter, embed, rerank, None
    return fast


def test_retrieval_has_a_span_per_call(spans):
    asyncio.run(fake_retriever().search("the question"))
    names = sorted(s.name for s in spans.get_finished_spans())
    assert names == sorted(
        ["qa.rewrite", "embeddings voyage-4-lite", "embeddings voyage-4-lite", "search kw",
         "search vec", "search kw", "search vec", "qa.fuse", "rerank rerank-3-lite"]
    )  # fmt: skip
    knn = next(s for s in by_name(spans, "search vec"))
    assert knn.attributes["db.system.name"] == "opensearch"
    assert knn.attributes["qa.search"] == "knn"
    assert knn.attributes["db.response.returned_rows"] in (1, 2)
    assert one(spans, "qa.rewrite").attributes["qa.rewrite.queries"] == 1
    assert not by_name(spans, "acl.scope")  # no user, no scope span


def test_a_users_scope_records_counts_not_names(spans):
    scope = SimpleNamespace(principals=frozenset({"everyone", "user:ben-carter"}),
                            docs=frozenset({"d"}), check=lambda fused, docs: None)  # fmt: skip
    asyncio.run(fake_retriever(scope).search("the question", user="ben-carter"))
    span = one(spans, "acl.scope")
    assert span.attributes["qa.acl.principals"] == 2
    assert span.attributes["qa.acl.documents"] == 1
    text = json.dumps([dict(s.attributes) for s in spans.get_finished_spans()], default=str)
    assert "ben-carter" not in text
    assert one(spans, "qa.fuse").attributes["qa.acl.checked"] is True


# ---------------------------------------------------------------- the server span


def test_the_server_span_parents_spans_made_while_streaming(spans, monkeypatch):
    from collections.abc import AsyncIterator

    from fastapi import FastAPI
    from fastapi.sse import EventSourceResponse, ServerSentEvent
    from fastapi.testclient import TestClient

    monkeypatch.setattr(tracing, "setup", lambda: True)
    app = FastAPI()

    @app.post("/api/ask", response_class=EventSourceResponse)
    async def ask() -> AsyncIterator[ServerSentEvent]:
        root = tracing.start("qa.ask")
        for n in range(3):
            yield ServerSentEvent(event="token", data={"n": n})
        root.end()

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    assert tracing.instrument(app)
    with TestClient(app) as client:
        assert client.post("/api/ask").status_code == 200
        assert client.get("/api/health").status_code == 200
    server = [s for s in spans.get_finished_spans() if s.name.startswith("POST")]
    assert len(server) == 1  # no span per SSE event, none for the health check
    assert one(spans, "qa.ask").parent.span_id == server[0].context.span_id
    assert not [s for s in spans.get_finished_spans() if "health" in s.name]
