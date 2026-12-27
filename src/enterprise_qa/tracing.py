"""OpenTelemetry tracing for the app: one trace per question, exported to Langfuse Cloud.

    # .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY (and LANGFUSE_HOST for the US region)
    # config.toml: enabled = true under [tracing], then start the server as usual

Off by default (`[tracing] enabled = false`). Then no tracer provider is set, `span` hands back
OpenTelemetry's invalid span without touching the context, and evals, CLI runs and tests run as
before. With QA_FAKE_APIS set (load tests), tracing stays off unless QA_TRACE=1: the free
Langfuse plan is 50k units a month and every span is one. On, the server's FastAPI app gets a
server span per request, and the pipeline adds a child span per stage (docs/observability.md).

Export is OTLP over HTTP/protobuf to `<host>/api/public/otel/v1/traces`. Auth is HTTP Basic
with the project's public and secret key (Langfuse's API reference); with LANGFUSE_PROJECT_ID
set it is a Bearer secret key plus a `langfuse-project-id` header instead (Langfuse's OTel
page). `x-langfuse-ingestion-version: 4` makes traces appear in real time.

Attribute names follow the OpenTelemetry semantic conventions where one fits: `gen_ai.*` for
Claude and Voyage calls, `db.*` for OpenSearch. `langfuse.*` attributes type the observations
(Claude calls are generations) and name the trace. Ours are under `qa.*`.

What goes to Langfuse: `content = "none"` sends metadata only (counts, chunk ids, tokens, cost);
"qa" adds the question, the final answer and the rewrite's queries; "all" adds the context
blocks, every Claude prompt, S2's note, both drafts and the quotes, for a request that names a
user only with `all_with_user` (docs/observability.md, D37). Never, at any level: user names,
principals, groups or keys; a permission scope records counts, not who.

The trace id goes into the request log row and the SSE `done` event (`Done.trace_id`), so a slow
row in data/logs/app-requests.jsonl can be found in Langfuse by its trace id.
"""

import base64
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import INVALID_SPAN, Span, SpanKind, Status, StatusCode

from enterprise_qa.config import load_config

TRACER_NAME = "enterprise_qa"
CLIENT = SpanKind.CLIENT

_provider = None  # the SDK TracerProvider when tracing is on; None means every span is a no-op


def enabled() -> bool:
    return _provider is not None


def use_provider(provider) -> None:
    """Trace into `provider` (tests pass one with an in-memory exporter); None turns it off."""
    global _provider
    _provider = provider


KEY_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
OTEL_PATH = "/api/public/otel/v1/traces"


class TracingConfigError(RuntimeError):
    """Tracing is on but cannot export; the message names variables, never their values."""


def wanted(env: Mapping[str, str] | None = None) -> bool:
    """`[tracing] enabled`, except under QA_FAKE_APIS (load tests) unless QA_TRACE=1.
    QA_TRACE=0 turns it off whatever the config says (the test suite sets it)."""
    env = os.environ if env is None else env
    if env.get("QA_TRACE") == "0" or not load_config().tracing.enabled:
        return False
    return not env.get("QA_FAKE_APIS") or env.get("QA_TRACE") == "1"


def langfuse_exporter_args(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Endpoint and headers for Langfuse's OTLP endpoint, from the keys in the environment."""
    env = os.environ if env is None else env
    if missing := [name for name in KEY_VARS if not env.get(name)]:
        raise TracingConfigError(
            f"tracing is on but {', '.join(missing)} is not set: add it to .env "
            "(Langfuse project settings, API keys) or set enabled = false under [tracing]"
        )
    host = (env.get("LANGFUSE_HOST") or load_config().tracing.host).rstrip("/")
    headers = {"x-langfuse-ingestion-version": "4"}
    if project := env.get("LANGFUSE_PROJECT_ID"):
        headers["Authorization"] = f"Bearer {env['LANGFUSE_SECRET_KEY']}"
        headers["langfuse-project-id"] = project
    else:
        pair = f"{env['LANGFUSE_PUBLIC_KEY']}:{env['LANGFUSE_SECRET_KEY']}".encode()
        headers["Authorization"] = f"Basic {base64.b64encode(pair).decode()}"
    return {"endpoint": host + OTEL_PATH, "headers": headers}


def setup() -> bool:
    """Start tracing from `[tracing]` in config.toml. Returns whether it is on. Idempotent."""
    if _provider is not None:
        return True
    if not wanted():
        return False
    from dotenv import load_dotenv

    from enterprise_qa.config import ROOT

    load_dotenv(ROOT / ".env")
    settings = load_config().tracing
    exporter_args = langfuse_exporter_args()
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.service_name}),
        sampler=ParentBased(TraceIdRatioBased(settings.sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(**exporter_args)))
    use_provider(provider)
    return True


def instrument(app) -> bool:
    """A server span per HTTP request, when tracing is on. Call before the app starts.
    `/api/ask` has none: Langfuse reads a trace's input and output from its root observation,
    so `qa.ask` (question in, answer out) must be the root, not a child of an empty HTTP span."""
    if not setup():
        return False
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=_provider,
        excluded_urls="api/health,api/ask",
        exclude_spans=["receive", "send"],  # an answer streams ~90 events: one span, not 90
    )
    return True


def shutdown() -> None:
    """Flush what is buffered; the batch processor exports every few seconds otherwise."""
    if _provider is not None:
        _provider.shutdown()


def content() -> bool:
    """Whether the question, the final answer and the rewritten queries go to Langfuse."""
    return enabled() and load_config().tracing.content in ("qa", "all")


def full_text(user_given: bool = False) -> bool:
    """Whether prompts, drafts, S2's note and quotes go too (`content = "all"`); for a request
    that names a user only with `all_with_user`, since a prompt holds that user's chunks."""
    settings = load_config().tracing
    return enabled() and settings.content == "all" and (not user_given or settings.all_with_user)


def messages(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A Claude request as the chat messages Langfuse renders: the system prompt first."""
    system = request.get("system")
    if isinstance(system, list):  # blocks, e.g. with cache_control
        system = "".join(b.get("text", "") for b in system)
    head = [{"role": "system", "content": system}] if system else []
    return head + [dict(m) for m in request.get("messages", [])]


def set_text(target: Span, input: Any = None, output: Any = None) -> None:
    """Full-text input and output, for `full_text()` callers; replaces a summary already set."""
    if not target.is_recording():
        return
    if input is not None:
        target.set_attribute("langfuse.observation.input", json.dumps(input, ensure_ascii=False))
    if output is not None:
        target.set_attribute("langfuse.observation.output", json.dumps(output, ensure_ascii=False))


def as_json(value: Any) -> str | None:
    """Langfuse reads observation input and output as JSON strings."""
    return json.dumps(value, ensure_ascii=False) if content() else None


def set_io(target: Span, input: Any = None, output: Any = None) -> None:
    """Input and output of an observation, only with `content = "qa"`."""
    if not content():
        return
    set_attrs(target, **{
        "langfuse.observation.input": as_json(input) if input is not None else None,
        "langfuse.observation.output": as_json(output) if output is not None else None,
    })  # fmt: skip


def set_summary(
    target: Span, output: Mapping[str, Any] | None = None, input: Mapping[str, Any] | None = None
) -> None:
    """Metadata-only input and output (counts, ids, styles, verdicts, tokens; never document,
    prompt or draft text), at every content level, so each step in Langfuse shows what it took
    and returned instead of "undefined". With content "qa", `question` may be added to `input`
    by the caller through `with_question`."""
    if not target.is_recording():
        return
    if input is not None:
        target.set_attribute("langfuse.observation.input", json.dumps(dict(input)))
    if output is not None:
        target.set_attribute("langfuse.observation.output", json.dumps(dict(output)))


def with_question(summary: Mapping[str, Any], question: str) -> dict[str, Any]:
    """`summary` plus the question when content is "qa"; the question alone is level 2's text."""
    return {**summary, "question": question} if content() else dict(summary)


def _clean(attrs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attrs.items() if v is not None}


def start(name: str, kind: SpanKind = SpanKind.INTERNAL, **attrs: Any) -> Span:
    """A span under the current one that is not made current: for spans that stay open across
    an async generator's `yield`, where attaching a context would leak to the reader. Pair it
    with `use` for the code between yields, and `finish` it yourself."""
    if _provider is None:
        return INVALID_SPAN
    tracer = _provider.get_tracer(TRACER_NAME)
    return tracer.start_span(name, kind=kind, attributes=_clean(attrs))


@contextmanager
def use(span: Span) -> Iterator[Span]:
    """Make `span` current inside the block (tasks created there inherit it); never ends it.
    Use it only around code without a `yield`."""
    if _provider is None or not span.get_span_context().is_valid:
        yield span
        return
    with trace.use_span(span, end_on_exit=False):
        yield span


@contextmanager
def span(name: str, kind: SpanKind = SpanKind.INTERNAL, **attrs: Any) -> Iterator[Span]:
    """A child of the current span for the block, in sync or async code. An exception sets the
    span's status to error and is recorded on it; a cancellation is not an error."""
    if _provider is None:
        yield INVALID_SPAN
        return
    tracer = _provider.get_tracer(TRACER_NAME)
    with tracer.start_as_current_span(name, kind=kind, attributes=_clean(attrs)) as s:
        yield s


def current() -> Span:
    return trace.get_current_span()


def set_attrs(target: Span, **attrs: Any) -> None:
    if target.is_recording():
        target.set_attributes(_clean(attrs))


def fail(target: Span, error: BaseException) -> None:
    """Mark a span failed for an error that the code turns into an event instead of raising."""
    if target.is_recording():
        target.record_exception(error)
        target.set_status(Status(StatusCode.ERROR, f"{type(error).__name__}: {error}"))


def trace_id(target: Span) -> str:
    """The span's trace id as OTLP sends it (32 hex digits), or "" when not traced."""
    context = target.get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else ""


def chat_attrs(model: str, call: str, **extra: Any) -> dict[str, Any]:
    """GenAI inference attributes for a Claude call (Anthropic refinement of the conventions)."""
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "anthropic",
        "gen_ai.request.model": model,
        "langfuse.observation.type": "generation",
        "qa.call": call,  # s2, answer, quotes or rewrite
        **extra,
    }


def record_usage(target: Span, message: Any, usd: float | None = None) -> None:
    """Tokens, stop reason and cost of a Claude reply. Anthropic counts cache reads and writes
    apart from input_tokens; the conventions add them into gen_ai.usage.input_tokens."""
    if not target.is_recording() or message is None:
        return
    usage = getattr(message, "usage", None)
    attrs: dict[str, Any] = {"qa.usd": usd, "gen_ai.usage.cost": usd}
    if usage is not None:
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        attrs["gen_ai.usage.input_tokens"] = (usage.input_tokens or 0) + read + write
        attrs["gen_ai.usage.output_tokens"] = usage.output_tokens or 0
        if read:
            attrs["gen_ai.usage.cache_read.input_tokens"] = read
        if write:
            attrs["gen_ai.usage.cache_write.input_tokens"] = write
    if stop := getattr(message, "stop_reason", None):
        attrs["gen_ai.response.finish_reasons"] = [stop]
    if model := getattr(message, "model", None):
        if isinstance(model, str):
            attrs["gen_ai.response.model"] = model
    set_attrs(target, **attrs)
