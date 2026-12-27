# Observability: one trace per question, in Langfuse

**Status:** on (owner, 2026-12-27), exporting to the owner's Langfuse Cloud project in the US region. Tested with an in-memory exporter and a mocked OTLP exporter (`tests/test_tracing.py`, 23 tests; the suite forces tracing off with `QA_TRACE=0`), and end to end against Langfuse with fake APIs: 14 observations per trace, 0 export failures, `qa.ask` the root.

**In short:**
- **One trace per question.** Each question is one OpenTelemetry trace, exported over OTLP to **Langfuse Cloud**. The trace has an observation per stage: search, context, S2, both answer drafts and quotes. Langfuse shows every Claude call as a **generation**, with its model, tokens and cost.
- **What goes to Langfuse** (`content = "all"`, `all_with_user = true`, the owner's choice, D37): the question and final answer, the rewrite's queries, the context blocks with their text, every Claude prompt, S2's verdict and note, both drafts (the cancelled one up to where it stopped) and the quotes, also for requests that name a user. Every other step gets a metadata summary (counts, chunk ids, tokens), so no observation shows "undefined". **Never:** user names, principals, groups or keys (section 4).
- **Nothing changes when tracing is off.** The default is `[tracing] enabled = false`. No tracer provider and no exporter are set up, and a span costs about 0.5 µs. Evals and CLI runs use the sync `Retriever`, which has no spans. With `QA_FAKE_APIS` set (load tests), tracing stays off unless `QA_TRACE=1`.
- **The trace id is in two places:** the `done` event and each row of `data/logs/app-requests.jsonl`. So a slow request in the log can be found in Langfuse. The JSONL log is otherwise unchanged, and the latency tables (E31-E35) are still computed from it.

---

## 1. What a trace looks like

```
qa.ask                             the root; trace "qa"; input = question, output = final answer
   ├─ qa.retrieve                  chunks returned
   │  ├─ acl.scope                 only with a user: principals and documents counted
   │  ├─ qa.rewrite                generation: Claude Haiku writes 2-3 queries (D34); output = them
   │  ├─ embeddings voyage-4-lite  embedding, one per query
   │  ├─ search <bm25 index>       retriever: db.system.name = opensearch, rows returned
   │  ├─ search <vector index>     retriever: the two searches of a query run at once
   │  ├─ qa.fuse                   RRF, and the permission check when a user is given
   │  └─ rerank rerank-3-lite      documents reranked (300 since D34)
   ├─ qa.context                   blocks in the 5,000-token context
   ├─ chat claude-haiku-5-5        generation, S2: qa.s2.verdict  ┐ start together (A3, D30)
   ├─ chat claude-haiku-5-5        generation, plain draft        │ the one S2 does not choose
   ├─ chat claude-haiku-5-5        generation, candidates draft   ┘ ends with qa.cancelled = true
   └─ qa.quotes
      └─ chat claude-haiku-5-5     generation, one per quote group, in parallel (D27)
```

| Observation | What it times | Main attributes |
| --- | --- | --- |
| `qa.ask` | The whole question, from the first event to `done` | `langfuse.trace.name = qa`, `langfuse.trace.tags = [tag]`, input and output (with `content = "qa"`), `qa.request_id`, `qa.verdict`, `qa.style`, `qa.usd`, `qa.ttft_ms`, `qa.total_ms`, `qa.error`; `qa.abandoned` if the reader left |
| `qa.retrieve` | `AsyncRetriever.search` (embed, searches, fuse, rerank) | `qa.retrieve.chunks` |
| `chat <model>` | One Claude call, typed `generation` | `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`, `gen_ai.usage.cost` (the same as `qa.usd`), `gen_ai.response.finish_reasons`, `gen_ai.response.time_to_first_chunk` (drafts), `qa.call` (s2, answer, quotes, rewrite) |
| `embeddings <model>`, `rerank <model>` | One Voyage call | `gen_ai.provider.name = voyage`, `gen_ai.request.model`, `qa.rerank.documents` |
| `search <index>` | One OpenSearch query, typed `retriever` | `db.system.name = opensearch`, `db.collection.name`, `db.response.returned_rows`, `qa.search` (bm25 or knn) |

**How an observation gets its parent:**
- **Through tasks.** Asyncio tasks copy the current context when they are created. S2 and both drafts are created inside a block where `qa.ask` is current, so they become its children and overlap on the timeline. The quote calls run under `asyncio.gather` the same way.
- **Open across `yield`s, but never current while one is pending.** `qa.ask` stays open across the generator's `yield`s. Attaching its context across a `yield` would leak it to the reader, so the stages between yields each run in a `tracing.use(root)` block.
- **A cancelled draft is not an error.** The draft S2 did not choose ends with `qa.cancelled = true`, the tokens it had used, and the cost it still pays. Its text is never sent.

**Errors:** an exception inside a stage sets that span's status to error and records the exception. The pipeline turns failures into an `error` event instead of raising, so `qa.ask` is marked failed by hand (`tracing.fail`).

## 2. Set it up and run it

**Once, by the owner** (Claude does not create accounts or handle keys):
1. Create a project at `https://cloud.langfuse.com` (EU) or `https://us.cloud.langfuse.com` (US).
2. In the project settings, create API keys. Add them to `.env`:
   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com    # or https://us.cloud.langfuse.com
   ```
   `LANGFUSE_PROJECT_ID` is optional. With it, auth switches from Basic to Bearer (section 5).
3. In `config.toml`, under `[tracing]`, set `enabled = true`.

If tracing is on and a key is missing, the app stops at start-up. The error names the missing variable and never prints a value.

**Smoke test, $0 in API calls** (every paid API faked; about 3 traces, ~60 Langfuse units):
```bash
QA_FAKE_APIS=1 QA_TRACE=1 uv run uvicorn enterprise_qa.server:app --port 8765

for q in "How did we fix the login outage?" "Who owns the billing service?" "What is our SSO setup?"; do
  curl -s -N -X POST localhost:8765/api/ask -H 'content-type: application/json' \
       -d "{\"question\":\"$q\",\"tag\":\"trace-smoke\"}" | grep -A1 '^event: done' | tail -1
done
tail -3 data/logs/app-requests-fake.jsonl | python3 -c "import json,sys; [print(json.loads(l)['trace_id']) for l in sys.stdin]"
```

Stopping the server flushes the remaining spans. Then, in Langfuse:
1. Open **Tracing → Traces** and filter by tag `trace-smoke`. There should be 3 traces named `qa`.
2. Open one. Its input is the question and its output the answer. The tree is that of section 1, with the S2 and draft generations overlapping on the timeline.
3. Search by a trace id from the log to find the same trace.

**Finding a slow request:**
1. Sort `data/logs/app-requests.jsonl` by `ttft_ms` or `total_ms`, and take the row's `trace_id`.
2. Find that trace in Langfuse.
3. The longest bar on its timeline shows the stage. Its attributes show why: token counts, chunks reranked, rows returned, or a retry (which shows as a longer `chat` span).

**Units budget:** the free Hobby plan has 50,000 units a month, and each trace and observation is one unit. A question is about 20 units, so 50,000 units is about 2,500 questions. That is why fake-API load tests stay untraced unless `QA_TRACE=1`. **A traced load test must lower `sample_ratio`:** E32 made 1,159 requests, and at 1.0 it would use about half a month's units. 0.05 keeps about 60 traces.

## 3. Choices

| Choice | Why |
| --- | --- |
| Langfuse Cloud over OTLP (owner) | It shows LLM calls as generations with tokens and cost, next to the retrieval steps. Self-hosted Langfuse needs at least 16 GiB of memory and 100 GiB of disk, more than this laptop has next to OpenSearch. OTLP keeps the code vendor-neutral: Jaeger was the first exporter, and only the endpoint and headers changed |
| Content level "qa" (owner) | The question and the answer make a trace readable. Context chunks would carry company documents out and cost many units |
| The final answer is on `qa.ask` only | Both drafts stream before S2 chooses. Putting text on the root alone guarantees the unchosen draft is never sent |
| Off by default, and off under `QA_FAKE_APIS` unless `QA_TRACE=1` | Evals, tests and load-test baselines stay as measured, and a load test cannot spend the month's units by accident |
| `BatchSpanProcessor` | Export happens off the request path |
| FastAPI `exclude_spans=["receive", "send"]` | An answer is about 90 SSE events; without it, each would be its own span and unit |
| JSONL request log kept | It feeds the latency tables and needs no outside service |

## 4. What goes out, and what never does

| Level | Sent to Langfuse |
| --- | --- |
| `none` | Metadata only: models, tokens, cost, timings, S2 verdict, counts and chunk ids |
| `qa` | Also the question (input of `qa.ask` and the retrieval steps), the final answer (output of `qa.ask`) and the rewrite's queries |
| `all` (**on**) | Also the context blocks with text (output of `qa.context`), each Claude call's prompt as chat messages (system, user), S2's verdict and note, each draft's text (the cancelled one: `text_so_far`), each quote call's reply and the quotes |
| `all_with_user = true` (**on**) | `all` also for a request that names a user; with false, those stay at `qa` |

Never sent at any level: user names, principals or groups (a scope records counts only), API keys, headers.

**The trade-off (D37).** A prompt holds the permitted chunks of whoever asked. Langfuse has no per-document access rules, so anyone with access to the project reads every user's chunks there, for 30 days on Hobby. The data here is synthetic (EnterpriseRAG-Bench, MIT), and debugging a wrong answer needs exactly what the model read, so the owner chose full text, user requests included. For a real company the default would be `qa` with `all_with_user = false`, or a self-hosted Langfuse with the corpus's access rules.

## 5. What was verified, and where (2026-12-27)

| What | Value | Source |
| --- | --- | --- |
| OTLP endpoint | `<host>/api/public/otel/v1/traces` for exporters that need the signal path; base `/api/public/otel`; EU `cloud.langfuse.com`, US `us.cloud.langfuse.com` | langfuse.com/integrations/native/opentelemetry |
| Transport | OTLP over HTTP, JSON or protobuf; gRPC not supported | same page |
| Auth | The OTel page shows `Authorization: Bearer <secret key>` plus `langfuse-project-id`. The API reference documents HTTP Basic with the public key as user and the secret key as password. **Chosen:** Basic by default, because it needs only the two keys from the project settings; Bearer when `LANGFUSE_PROJECT_ID` is set | langfuse.com/integrations/native/opentelemetry, langfuse.com/docs/opentelemetry/get-started, api.reference.langfuse.com |
| Real-time ingestion | `x-langfuse-ingestion-version: 4`; without it, data "can be delayed by up to 10 minutes" | langfuse.com/integrations/native/opentelemetry |
| Observation types | `langfuse.observation.type`: span, generation, event, embedding, agent, tool, chain, retriever, guardrail, evaluator; an explicit type wins over inference from a model name | same page |
| Input and output | `langfuse.observation.input` / `.output`, JSON strings, take precedence. Trace-level input and output are deprecated; v4 reads the root observation's | same page |
| Trace attributes | `langfuse.trace.name` (else the root span's name), `langfuse.trace.tags` (string array) | same page |
| Usage and cost | `gen_ai.usage.*` for usage, `gen_ai.usage.cost` for the total cost; model from `gen_ai.request.model` | same page |
| Free plan | Hobby: 50k units a month, 30 days of data, 2 users, no card; a unit is each trace, observation or score | langfuse.com/pricing |
| Self-hosting | 7 services; at least 4 cores, 16 GiB memory, 100 GiB disk | langfuse.com/self-hosting/docker-compose |
| Python packages | `opentelemetry-api` / `-sdk` / `-exporter-otlp-proto-http` 1.46.2, `opentelemetry-instrumentation-fastapi` 0.67b2; `OTLPSpanExporter(endpoint=, headers=)` | PyPI; installed packages' signatures |
| GenAI and DB attributes | `gen_ai.provider.name = anthropic`; cache tokens added into `gen_ai.usage.input_tokens`; `db.system.name = opensearch` | `open-telemetry/semantic-conventions-genai`; opentelemetry.io db registry |

## 6. Interview questions

1. **"P99 time to first token doubled overnight. How do you find out why?"** Take the slowest rows of the request log and open their traces. Find the longest bar before the first token, and check whether it is the same stage each time. Under A3 that is the S2 or answer generation. A long generation with normal token counts points at the API, and a long `rerank` with 300 documents at the reranker's depth (D34). Then confirm on the aggregate: the log's `ms` per stage over all rows, not only the traced ones.
2. **"Your trace store bills per span. How do you keep the useful traces?"** Head sampling by trace id (`sample_ratio`, parent-based) keeps whole traces and cuts volume evenly, but it keeps as few slow traces as fast ones. Tail sampling in an OpenTelemetry Collector keeps every trace over a threshold or with an error. Fewer spans per trace help too: SSE events are not spans here.
3. **"Traces can leak what they are meant to debug. What did you send out?"** Everything the model read and wrote: prompts with their chunks, drafts, S2's note, quotes. That is a choice for a synthetic corpus, made so a wrong answer can be debugged from its trace. The trace store has wider access than the documents, so with real company data the level would be `qa` (question and answer only) and never full text for permissioned requests, or Langfuse self-hosted with the corpus's access rules. Who asked is never sent at any level; a permission scope keeps only counts.
