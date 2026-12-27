"""Tracing (tracing.py): the span tree of one request, with every paid API faked, for $0."""

import asyncio
import base64
import json
import os
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from test_pipeline import FakeClient, pipeline

from enterprise_qa import tracing
from enterprise_qa.config import Tracing, load_config
from enterprise_qa.retrieve import AsyncRetriever

QUOTES = [{"sentence": 1, "block": 1, "quote": "rolled back v2.3"}]
PIECES = ["We rolled ", "back v2.3 [1]."]


def level(monkeypatch, content: str = "qa", all_with_user: bool = False) -> None:
    """Pin what tracing sends, whatever config.toml says."""
    settings = SimpleNamespace(
        tracing=Tracing(enabled=True, content=content, all_with_user=all_with_user)
    )
    monkeypatch.setattr(tracing, "load_config", lambda: settings)


@pytest.fixture
def spans(monkeypatch):
    """Tracing on, into memory, at content "qa"; off again after the test."""
    level(monkeypatch)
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


def attribute_text(exporter) -> str:
    return json.dumps([dict(s.attributes) for s in exporter.get_finished_spans()], default=str)


def test_content_qa_sends_the_question_and_the_final_answer_and_no_chunk(tmp_path, spans):
    asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    root = one(spans, "qa.ask").attributes
    assert json.loads(root["langfuse.observation.input"]) == "How was the outage fixed?"
    assert json.loads(root["langfuse.observation.output"]) == "We rolled back v2.3."
    assert root["langfuse.trace.name"] == "qa" and root["langfuse.trace.tags"] == ("t",)
    others = [s for s in spans.get_finished_spans() if s.name != "qa.ask"]
    question = "How was the outage fixed?"
    summary_keys = {"blocks", "budget_tokens", "call", "cancelled", "candidates", "chunk_ids",
                    "chunks", "dimensions", "documents", "lists", "method", "acl_checked",
                    "output_tokens", "queries", "question", "quotes", "quotes_found", "reason",
                    "rows", "search", "sentences", "size", "filtered", "stop_reason", "style",
                    "tokens", "top",
                    "verdict"}  # fmt: skip
    for s in others:  # below the root: the question, rewrites, counts and ids; no other text
        for key in ("langfuse.observation.input", "langfuse.observation.output"):
            if key not in s.attributes:
                continue
            value = json.loads(s.attributes[key])
            if isinstance(value, dict):
                assert set(value) <= summary_keys, (s.name, set(value) - summary_keys)
                assert value.get("question", question) == question
            elif isinstance(value, list):  # the rewrite's queries
                assert s.name == "qa.rewrite"
            else:
                assert value == question or s.name.startswith("embeddings"), s.name
    text = attribute_text(spans)
    for words in ("Invoices", "Login outage", "Billing", "Source:"):  # other chunks, titles
        assert words not in text


def test_content_all_sends_prompts_drafts_the_s2_note_and_quotes(tmp_path, spans, monkeypatch):
    level(monkeypatch, "all")
    asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    chats = by_name(spans, "chat claude-haiku-5-5")
    s2 = next(s for s in chats if s.attributes["qa.call"] == "s2").attributes
    prompt = json.loads(s2["langfuse.observation.input"])
    assert prompt[0]["role"] == "system" and prompt[1]["role"] == "user"
    assert "outage" in json.dumps(prompt)  # the question and the blocks
    assert set(json.loads(s2["langfuse.observation.output"])) == {"verdict", "note"}
    plain = next(s for s in chats if s.attributes.get("qa.answer.style") == "plain").attributes
    assert json.loads(plain["langfuse.observation.output"]) == "".join(PIECES)  # the draft
    context = json.loads(one(spans, "qa.context").attributes["langfuse.observation.output"])
    assert context and {"chunk_id", "title", "text"} <= set(context[0])
    quotes = one(spans, "qa.quotes").attributes
    assert json.loads(quotes["langfuse.observation.output"])[0]["quote"] == "rolled back v2.3"


def test_content_all_names_a_user_only_with_all_with_user(monkeypatch):
    tracing.use_provider(object())  # on, without spans
    try:
        level(monkeypatch, "all")
        assert tracing.full_text() and not tracing.full_text(user_given=True)
        level(monkeypatch, "all", all_with_user=True)
        assert tracing.full_text(user_given=True)
        level(monkeypatch, "qa", all_with_user=True)
        assert not tracing.full_text() and not tracing.full_text(user_given=True)
    finally:
        tracing.use_provider(None)


def test_content_none_sends_no_text(tmp_path, spans, monkeypatch):
    monkeypatch.setattr(tracing, "content", lambda: False)
    asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    text = attribute_text(spans)
    for words in ("outage", "rolled back", "Login", "Invoices"):
        assert words not in text


def test_claude_calls_are_generations_with_cost(tmp_path, spans):
    asked(pipeline(tmp_path, FakeClient("sufficient", PIECES, QUOTES)))
    chats = by_name(spans, "chat claude-haiku-5-5")
    assert chats and all(c.attributes["langfuse.observation.type"] == "generation" for c in chats)
    finished = [c for c in chats if not c.attributes.get("qa.cancelled")]
    assert all(c.attributes["gen_ai.usage.cost"] == c.attributes["qa.usd"] for c in finished)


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


def test_setup_is_off_under_the_test_suite_whatever_the_config_says():
    tracing.use_provider(None)
    assert os.environ["QA_TRACE"] == "0"  # tests/conftest.py
    assert tracing.setup() is False and not tracing.enabled()
    assert not tracing.wanted({"QA_TRACE": "0"})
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
    rewrite = one(spans, "qa.rewrite").attributes
    assert rewrite["qa.rewrite.queries"] == 1
    assert json.loads(rewrite["langfuse.observation.output"]) == ["rewrite one"]
    assert knn.attributes["langfuse.observation.type"] == "retriever"
    assert not by_name(spans, "acl.scope")  # no user, no scope span


def test_rerank_is_a_retriever_with_a_summary_not_an_undefined_generation(spans):
    asyncio.run(fake_retriever().search("the question"))
    rerank = one(spans, "rerank rerank-3-lite").attributes
    assert rerank["langfuse.observation.type"] == "retriever"  # else Langfuse infers a generation
    summary = json.loads(rerank["langfuse.observation.output"])
    assert set(summary) == {"documents", "tokens", "top"}  # counts and chunk ids, no text
    assert summary["documents"] == len(summary["top"]) or summary["documents"] > 0
    for s in by_name(spans, "search kw") + by_name(spans, "search vec"):
        assert set(json.loads(s.attributes["langfuse.observation.output"])) == {"rows", "top"}


def test_a_users_scope_records_counts_not_names(spans):
    scope = SimpleNamespace(principals=frozenset({"everyone", "user:ben-carter"}),
                            docs=frozenset({"d"}), check=lambda fused, docs: None)  # fmt: skip
    asyncio.run(fake_retriever(scope).search("the question", user="ben-carter"))
    span = one(spans, "acl.scope")
    assert span.attributes["qa.acl.principals"] == 2
    assert span.attributes["qa.acl.documents"] == 1
    assert json.loads(span.attributes["langfuse.observation.output"]) == {
        "principals": 2,
        "documents": 1,
    }
    text = json.dumps([dict(s.attributes) for s in spans.get_finished_spans()], default=str)
    assert "ben-carter" not in text
    assert one(spans, "qa.fuse").attributes["qa.acl.checked"] is True


# ---------------------------------------------------------------- the server span


def test_qa_ask_is_the_root_and_other_routes_get_a_server_span(spans, monkeypatch):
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

    @app.get("/api/doc/{doc_id}")
    def doc(doc_id: str) -> dict:
        return {"doc": doc_id}

    assert tracing.instrument(app)
    with TestClient(app) as client:
        assert client.post("/api/ask").status_code == 200
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/doc/d1").status_code == 200
    finished = spans.get_finished_spans()
    assert not [s for s in finished if s.name.startswith("POST")]  # no empty span above qa.ask
    assert one(spans, "qa.ask").parent is None  # Langfuse reads the trace's input/output here
    assert not [s for s in finished if "health" in s.name]
    assert [s for s in finished if s.name.startswith("GET /api/doc")]  # other routes are traced


# ---------------------------------------------------------------- export to Langfuse

FAKE_KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}


def test_the_exporter_targets_langfuse_with_basic_auth():
    args = tracing.langfuse_exporter_args({**FAKE_KEYS, "LANGFUSE_HOST": "https://us.example/"})
    assert args["endpoint"] == "https://us.example/api/public/otel/v1/traces"
    expected = "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    assert args["headers"]["Authorization"] == expected
    assert args["headers"]["x-langfuse-ingestion-version"] == "4"


def test_the_host_comes_from_config_unless_the_env_overrides_it():
    args = tracing.langfuse_exporter_args(FAKE_KEYS)
    assert args["endpoint"].endswith("/api/public/otel/v1/traces")
    assert args["endpoint"].startswith(load_config().tracing.host.rstrip("/"))


def test_a_project_id_switches_to_bearer_auth():
    args = tracing.langfuse_exporter_args({**FAKE_KEYS, "LANGFUSE_PROJECT_ID": "proj-1"})
    assert args["headers"]["Authorization"] == "Bearer sk-lf-test"
    assert args["headers"]["langfuse-project-id"] == "proj-1"


def test_missing_keys_fail_fast_and_never_show_values():
    with pytest.raises(tracing.TracingConfigError) as error:
        tracing.langfuse_exporter_args({"LANGFUSE_PUBLIC_KEY": "pk-lf-do-not-print"})
    message = str(error.value)
    assert "LANGFUSE_SECRET_KEY" in message and "pk-lf-do-not-print" not in message


def on(monkeypatch):
    settings = SimpleNamespace(tracing=Tracing(enabled=True))
    monkeypatch.setattr(tracing, "load_config", lambda: settings)


def test_fake_api_runs_are_not_traced_unless_asked(monkeypatch):
    on(monkeypatch)
    assert tracing.wanted({}) is True
    assert tracing.wanted({"QA_FAKE_APIS": "1"}) is False
    assert tracing.wanted({"QA_FAKE_APIS": "rerank"}) is False
    assert tracing.wanted({"QA_FAKE_APIS": "1", "QA_TRACE": "1"}) is True


def test_setup_builds_the_otlp_exporter_from_the_env(monkeypatch):
    on(monkeypatch)
    for name, value in FAKE_KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("QA_FAKE_APIS", raising=False)
    monkeypatch.delenv("QA_TRACE", raising=False)  # conftest turns tracing off; this test asks
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)  # never the real .env
    made = {}

    class Exporter:
        def __init__(self, **kwargs):
            made.update(kwargs)

        def export(self, spans):
            return None

        def shutdown(self):
            return None

        def force_flush(self, timeout_millis=None):
            return True

    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp

    monkeypatch.setattr(otlp, "OTLPSpanExporter", Exporter)
    tracing.use_provider(None)
    try:
        assert tracing.setup() is True
        host = Tracing(enabled=True).host.rstrip("/")  # what `on` configures
        assert made["endpoint"] == f"{host}/api/public/otel/v1/traces"
        assert made["headers"]["Authorization"].startswith("Basic ")
    finally:
        tracing.shutdown()
        tracing.use_provider(None)
