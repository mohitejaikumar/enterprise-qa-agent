"""The web app: the pipeline behind a streaming API, and the page that shows its answers.

    uv run uvicorn enterprise_qa.server:app --port 8000      # then open http://127.0.0.1:8000

    POST /api/ask           {"question": str, "tag": str, "user": str?} -> server-sent events
    GET  /api/examples      example questions from the dev split, one per question type
    GET  /api/doc/{doc_id}  a whole document, chunk by chunk, for "open full document" [?user=]
    GET  /api/health        whether the indices and chunks are loaded
    GET  /                  web/index.html

Startup loads the chunks and connects to OpenSearch, Anthropic and Voyage (Pipeline.load);
it takes about a minute. The pipeline is async (D31), so a stream holds no pool thread while
it waits.

With `[tracing] enabled`, every request is an OpenTelemetry trace sent to a local Jaeger
(tracing.py, docs/observability.md); the `done` event carries its trace id.

`user` (optional) searches and opens only what that user may read (acl.py, D33). It
stands in for the identity a real deployment takes from the login session, never from the
request body. With no user, everything is searched, as before.
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field, field_validator

from enterprise_qa import tracing
from enterprise_qa.config import ROOT, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.pipeline import Pipeline

PAGE = ROOT / "web" / "index.html"
EXAMPLE_TYPES = ("basic", "semantic", "project_related", "constrained", "conflicting_info",
                 "completeness", "info_not_found")  # fmt: skip


def acl_enabled() -> bool:
    """Whether `[acl] enabled` is on in config.toml (on since 2026-12-27, D33)."""
    return load_config().acl.enabled


ACL_OFF = "permissions are off: set enabled = true under [acl] in config.toml"


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=1_000)
    tag: str = Field(default="", max_length=40)
    user: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("user")
    @classmethod
    def _permissions_on(cls, user: str | None) -> str | None:
        if user is not None and not acl_enabled():
            raise ValueError(ACL_OFF)
        return user


def examples() -> list[tuple[str, str]]:
    """(type, question): the first dev question of each type, to show the range the eval covers."""
    dev = set(load_split()["dev"])
    first: dict[str, str] = {}
    for q in load_questions():
        if q.question_id in dev and q.question_type in EXAMPLE_TYPES:
            first.setdefault(q.question_type, q.question)
    return [(t, first[t]) for t in EXAMPLE_TYPES if t in first]


state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    fake = os.environ.get("QA_FAKE_APIS")
    if fake == "1":  # load tests of our own capacity, $0
        from enterprise_qa.fakes import load_pipeline

        pipeline = await load_pipeline()
    elif fake == "rerank":  # real Anthropic, no Voyage rerank tokens spent
        from enterprise_qa.fakes import load_with_fake_rerank

        pipeline = await load_with_fake_rerank()
    else:
        pipeline = await Pipeline.load()
    by_doc: dict[str, list[str]] = {}
    for chunk_id, chunk in pipeline.chunks.items():
        by_doc.setdefault(chunk.doc_id, []).append(chunk_id)
    for ids in by_doc.values():
        ids.sort(key=lambda c: int(c.rsplit("#", 1)[1]))
    state.update(pipeline=pipeline, by_doc=by_doc, examples=examples())
    yield
    state.clear()
    tracing.shutdown()  # export the spans still buffered


app = FastAPI(title="Enterprise search with citations", lifespan=lifespan)
tracing.instrument(app)  # a no-op unless [tracing] enabled; must run before the app starts


@app.post("/api/ask", response_class=EventSourceResponse)
async def ask(body: Ask) -> AsyncIterator[ServerSentEvent]:
    """Async, so streaming an event needs no thread from the pool (E33)."""
    pipeline: Pipeline = state["pipeline"]
    async for event in pipeline.ask(body.question.strip(), body.tag, body.user):
        yield ServerSentEvent(event=event.kind, data=event)


@app.get("/api/examples")
def get_examples() -> dict[str, list[str]]:
    pairs = state["examples"]
    return {"questions": [q for _, q in pairs], "types": [t for t, _ in pairs]}


@app.get("/api/doc/{doc_id}")
def get_doc(doc_id: str, user: str | None = None) -> dict[str, Any]:
    if user is not None and not acl_enabled():
        raise HTTPException(400, ACL_OFF)
    ids = state["by_doc"].get(doc_id)
    if user is not None and ids and not permitted(user, doc_id):
        ids = None  # a forbidden document looks like a missing one, so its id reveals nothing
    if not ids:
        raise HTTPException(404, f"no document {doc_id}")
    pipeline: Pipeline = state["pipeline"]
    chunks = [pipeline.chunks[c] for c in ids]
    return {
        "doc_id": doc_id,
        "title": chunks[0].title,
        "header": pipeline.heads.get(doc_id, ""),
        "chunks": [{"chunk_id": c.chunk_id, "text": c.text} for c in chunks],
    }


def permitted(user: str, doc_id: str) -> bool:
    """The same check as search: an unknown user is refused (403), not shown everything."""
    from enterprise_qa.acl import AclError, UnknownUser

    pipeline: Pipeline = state["pipeline"]
    if pipeline.scope is None:
        raise HTTPException(503, "permissions are not loaded")
    try:
        return doc_id in pipeline.scope(user).docs
    except UnknownUser as error:
        raise HTTPException(403, str(error)) from error
    except AclError as error:  # the ACL file or side index is missing or stale: fail closed
        raise HTTPException(503, str(error)) from error


@app.get("/api/health")
def health() -> dict[str, Any]:
    pipeline: Pipeline | None = state.get("pipeline")
    return {"ok": pipeline is not None, "chunks": len(pipeline.chunks) if pipeline else 0}


@app.get("/")
def page() -> FileResponse:
    return FileResponse(PAGE)
