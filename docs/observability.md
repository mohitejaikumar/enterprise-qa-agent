# Observability: one trace per question

**Status:** built and tested with an in-memory exporter (`tests/test_tracing.py`, 11 tests); off by default. The Jaeger smoke test (section 2) has not been run yet.

**In short:**
- Each question becomes one OpenTelemetry trace. The trace has a span per stage: search, context, S2, both answer drafts and quotes. Jaeger shows the trace as a timeline.
- **Nothing changes when tracing is off.** The default is `[tracing] enabled = false`. No tracer provider and no exporter are set up, and a span costs about 0.5 µs, measured over 100,000 spans. Evals and CLI runs use the sync `Retriever`, which has no spans.
- **The trace id is in two places:** the `done` event and each row of `data/logs/app-requests.jsonl`. So a slow request found in the log opens straight in Jaeger. The JSONL log is unchanged otherwise, and it is still what the latency tables (E31-E35) are computed from.
- **Question, answer and chunk text are not recorded,** and neither are user names (section 4).

---

## 1. What a trace looks like

```
POST /api/ask                      server span (FastAPI instrumentation)
└─ qa.ask                          verdict, style, usd, ttft_ms, total_ms, error
   ├─ qa.retrieve                  chunks returned
   │  ├─ acl.scope                 only with a user: principals and documents counted
   │  ├─ qa.rewrite                Claude Haiku writes 2-3 queries (D34), in parallel with:
   │  ├─ embeddings voyage-4-lite  one per query
   │  ├─ search <bm25 index>       db.system.name = opensearch, rows returned
   │  ├─ search <vector index>     the two searches of a query run at once
   │  ├─ qa.fuse                   RRF, and the permission check when a user is given
   │  └─ rerank rerank-3-lite      documents reranked (300 since D34)
   ├─ qa.context                   blocks in the 5,000-token context
   ├─ chat claude-haiku-5-5        S2: qa.s2.verdict              ┐ start together (A3, D30)
   ├─ chat claude-haiku-5-5        plain draft                    │ the one S2 does not choose
   ├─ chat claude-haiku-5-5        candidates draft               ┘ ends with qa.cancelled = true
   └─ qa.quotes
      └─ chat claude-haiku-5-5     one per quote group, in parallel (D27)
```

| Span | What it times | Main attributes |
| --- | --- | --- |
| `qa.ask` | The whole question, from the first event to `done` | `qa.request_id`, `qa.verdict`, `qa.style`, `qa.usd`, `qa.ttft_ms`, `qa.total_ms`, `qa.error`; `qa.abandoned` if the reader left |
| `qa.retrieve` | `AsyncRetriever.search` (embed, searches, fuse, rerank) | `qa.retrieve.chunks` |
| `chat <model>` | One Claude call | `gen_ai.operation.name = chat`, `gen_ai.provider.name = anthropic`, `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.response.time_to_first_chunk` (drafts), `qa.call` (s2, answer, quotes), `qa.usd` |
| `embeddings <model>`, `rerank <model>` | One Voyage call | `gen_ai.provider.name = voyage`, `gen_ai.request.model`, `qa.rerank.documents` |
| `search <index>` | One OpenSearch query | `db.system.name = opensearch`, `db.operation.name = search`, `db.collection.name`, `db.response.returned_rows`, `qa.search` (bm25 or knn) |

**How a span gets its parent, and three mistakes avoided:**
- **Parents through tasks.** Asyncio tasks copy the current context when they are created. S2 and both drafts are created inside a block where `qa.ask` is current, so they become its children and overlap on the timeline. The quote calls run under `asyncio.gather` the same way. The quote step no longer uses a thread pool (the request path has been async since D31).
- **`qa.ask` stays open across the generator's `yield`s but is never made current while one is pending.** Attaching a context across a `yield` would leak it to the reader. Detaching it from another task, when the reader leaves, fails. So the stages between yields each run in a `tracing.use(root)` block.
- **A cancelled draft is not an error.** OpenTelemetry records only `Exception` subclasses, and `CancelledError` is not one. The draft S2 did not choose ends with `qa.cancelled = true`, its tokens so far, and the cost it still pays.

**Errors:** an exception inside a stage sets that span's status to error and records the exception. The pipeline turns failures into an `error` event instead of raising, so `qa.ask` is marked failed by hand (`tracing.fail`).

**Sampling:** `sample_ratio` is a parent-based ratio on the trace id. The server span decides, and every child follows it, so a trace is either complete or absent. It never comes with only some of its spans.

## 2. Run it

```bash
# 1. Jaeger (in-memory, 512 MB cap). It sits under the `tracing` profile, so a plain
#    `docker compose up` leaves it off.
docker compose --profile tracing up -d jaeger
curl -sf http://127.0.0.1:16686/ >/dev/null && echo "jaeger up"

# 2. Tracing on: in config.toml, under [tracing], set enabled = true.

# 3. The app with every paid API faked ($0).
QA_FAKE_APIS=1 uv run uvicorn enterprise_qa.server:app --port 8765

# 4. Three questions. Each `done` event carries a trace_id.
for q in "How did we fix the login outage?" "Who owns the billing service?" "What is our SSO setup?"; do
  curl -s -N -X POST localhost:8765/api/ask -H 'content-type: application/json' \
       -d "{\"question\":\"$q\",\"tag\":\"trace-smoke\"}" | grep -A1 '^event: done' | tail -1
done

# 5. A trace from the log (the fake run logs to app-requests-fake.jsonl) and its spans in Jaeger.
#    The batch exporter sends every few seconds.
T=$(tail -1 data/logs/app-requests-fake.jsonl | python3 -c "import json,sys; print(json.load(sys.stdin)['trace_id'])")
sleep 6; curl -s "http://127.0.0.1:16686/api/traces/$T" | python3 -c "
import json,sys; d=json.load(sys.stdin)['data'][0]
print(len(d['spans']), 'spans:', sorted({s['operationName'] for s in d['spans']}))"
# open http://127.0.0.1:16686/trace/$T

# 6. Off again: enabled = false, then: docker compose --profile tracing stop jaeger
```

**Finding a slow request:**
1. Sort the log by `ttft_ms` or `total_ms`, and take the row's `trace_id`.
2. Open `/trace/<trace_id>`.
3. The longest bar shows the stage. Its attributes show why: token counts, chunks reranked, rows returned, and whether a retry happened (as a longer `chat` span).

With the real APIs, use `data/logs/app-requests.jsonl` instead.

## 3. Choices

| Choice | Why |
| --- | --- |
| OpenTelemetry SDK, OTLP over HTTP to a local Jaeger (owner, option A) | Vendor-neutral: Tempo, Honeycomb or Langfuse need only a different endpoint. Nothing leaves the laptop. Jaeger's timeline shows A3's overlap directly |
| Off by default, one `[tracing]` section | Evals, tests and load-test baselines stay as measured. A disabled span is a 0.5 µs no-op |
| `BatchSpanProcessor` | Export happens off the request path. A span is never sent while the reader waits |
| FastAPI `exclude_spans=["receive", "send"]` | An answer is about 90 SSE events. Without it, each would be its own span |
| Health check excluded | Polled by scripts; not worth a trace each |
| JSONL request log kept | It feeds the latency tables and needs no running service. Tracing adds the per-stage timeline that the log's `ms` totals cannot show for overlapping stages |

## 4. What is not recorded, on purpose

- **Text.** The question, the answer, the chunks, the quotes, the prompts and the rewritten queries are never recorded. The GenAI conventions mark message content as opt-in. `record_content = true` adds only the question, on `qa.ask`.
- **Who asked.** No user name or principal. `acl.scope` records how many principals and documents the user has, and `qa.ask` records whether a user was given at all. A trace of a permissioned search must not become a list of who can see what.
- **Secrets.** No API key, header or request body. The FastAPI instrumentation captures no headers unless configured to.
- **Load-test fakes.** Fake calls are traced like real ones, so a fake run's trace shows our own overhead, not the APIs'.

## 5. What was verified, and where (2026-12-27)

| What | Value | Source |
| --- | --- | --- |
| Python packages | `opentelemetry-api` / `-sdk` / `-exporter-otlp-proto-http` 1.46.2, `opentelemetry-instrumentation-fastapi` 0.67b2 (released 2026-12-17; extra `fastapi~=0.92`), all `requires_python >=3.10` | PyPI JSON API, `pypi.org/pypi/<name>/json` |
| APIs | `OTLPSpanExporter(endpoint=...)`, `TracerProvider(sampler=, resource=)`, `ParentBased(TraceIdRatioBased(r))`, `FastAPIInstrumentor.instrument_app(app, tracer_provider=, excluded_urls=, exclude_spans=)`, `trace.use_span` (records only `Exception` subclasses) | Signatures and source of the installed packages (`inspect`) |
| LLM span names and attributes | `{gen_ai.operation.name} {gen_ai.request.model}`, kind CLIENT; `gen_ai.provider.name` MUST be `anthropic`; cache read and write tokens are added into `gen_ai.usage.input_tokens`; message content is opt-in | `open-telemetry/semantic-conventions-genai`, `docs/anthropic/registry/spans/refinement.anthropic.gen_ai.client.inference.md` (the GenAI pages on opentelemetry.io now point there) |
| Retrieval spans | `gen_ai.retrieval.client` is deprecated in favour of database conventions, so OpenSearch calls use `db.*` | same repo, `docs/gen-ai/registry/spans/gen_ai.retrieval.client.md` |
| Database attributes | `db.system.name` (well-known value `opensearch`), `db.collection.name`, `db.operation.name`, `db.response.returned_rows` | opentelemetry.io/docs/specs/semconv/registry/attributes/db/ |
| Jaeger | `cr.jaegertracing.io/jaegertracing/jaeger:2.23.0`; UI 16686, OTLP gRPC 4317, OTLP HTTP 4318; `GET :16686/api/traces/{trace-id-hex}` (internal API, "subject to change") | jaegertracing.io/docs/latest/getting-started/ and /architecture/apis/ |

`voyage` and `rerank` are not well-known GenAI values, which the conventions allow for providers and operations they do not list.

## 6. Interview questions

1. **"P99 time to first token doubled overnight. How do you find out why?"** Take the slowest rows of the request log and open their traces. Find the longest bar before the first token, then check whether it is the same stage in each trace. Under A3 that is the S2 or answer `chat` span. A long span with normal token counts points at the API, which would show retries as a longer span. A long `rerank` with 300 documents points at the reranker's depth (D34). Then confirm on the aggregate: the log's `ms` per stage across all rows, not just the traced ones.
2. **"Why sample, and why decide at the root?"** At real traffic, keeping every trace costs storage and export bandwidth, and most traces of fast requests teach nothing. A parent-based ratio decides once per trace id, so a kept trace is whole, never a parent without its children. The weakness is that a uniform ratio keeps as few slow traces as fast ones. Tail-based sampling in an OpenTelemetry Collector (keep every trace over 10 s or with an error) fixes that, at the cost of buffering whole traces before deciding.
3. **"Traces of an enterprise search system can leak what they are meant to debug. What do you keep out?"** Prompt, answer and document text, because a trace store usually has wider access than the documents. User identities and group lists, because they map who can see what. Keys and headers. Here text is opt-in and records only the question, and a permission scope records counts. With content on, the trace store needs the same access control as the corpus, and a retention limit.
