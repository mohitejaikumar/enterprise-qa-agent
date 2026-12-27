"""OpenTelemetry tracing for the app: one trace per question, exported to a local Jaeger.

    docker compose --profile tracing up -d jaeger      # UI on http://127.0.0.1:16686
    # set enabled = true under [tracing] in config.toml, then start the server as usual

Off by default (`[tracing] enabled = false`). Then no tracer provider is set, `span` hands back
OpenTelemetry's invalid span without touching the context, and evals, CLI runs and tests run as
before. On, the server's FastAPI app gets a server span per request, and the pipeline adds a
child span per stage (docs/observability.md has the tree).

Attribute names follow the OpenTelemetry semantic conventions where one fits: `gen_ai.*` for
Claude and Voyage calls (GenAI conventions, Anthropic refinement), `db.*` for OpenSearch
(database conventions, `db.system.name = opensearch`). Ours are under `qa.*`.

Question, answer and chunk text are never recorded unless `record_content = true`, and then only
the question, on the `qa.ask` span. User names are never recorded: a permission scope records
how many principals it has.

The trace id goes into the request log row and the SSE `done` event (`Done.trace_id`), so a slow
row in data/logs/app-requests.jsonl opens in Jaeger at /trace/<trace_id>.
"""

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


def setup() -> bool:
    """Start tracing from `[tracing]` in config.toml. Returns whether it is on. Idempotent."""
    settings = load_config().tracing
    if not settings.enabled:
        return False
    if _provider is not None:
        return True
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.service_name}),
        sampler=ParentBased(TraceIdRatioBased(settings.sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.endpoint)))
    use_provider(provider)
    return True


def instrument(app) -> bool:
    """A server span per HTTP request, when tracing is on. Call before the app starts."""
    if not setup():
        return False
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=_provider,
        excluded_urls="api/health",
        exclude_spans=["receive", "send"],  # an answer streams ~90 events: one span, not 90
    )
    return True


def shutdown() -> None:
    """Flush what is buffered; the batch processor exports every few seconds otherwise."""
    if _provider is not None:
        _provider.shutdown()


def record_content() -> bool:
    return enabled() and load_config().tracing.record_content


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
    """The span's trace id as Jaeger shows it (32 hex digits), or "" when not traced."""
    context = target.get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else ""


def chat_attrs(model: str, call: str, **extra: Any) -> dict[str, Any]:
    """GenAI inference attributes for a Claude call (Anthropic refinement of the conventions)."""
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "anthropic",
        "gen_ai.request.model": model,
        "qa.call": call,  # s2, answer, quotes or rewrite
        **extra,
    }


def record_usage(target: Span, message: Any, usd: float | None = None) -> None:
    """Tokens, stop reason and cost of a Claude reply. Anthropic counts cache reads and writes
    apart from input_tokens; the conventions add them into gen_ai.usage.input_tokens."""
    if not target.is_recording() or message is None:
        return
    usage = getattr(message, "usage", None)
    attrs: dict[str, Any] = {"qa.usd": usd}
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
