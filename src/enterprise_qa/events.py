"""The events `POST /api/ask` streams, in order, as server-sent events (Phase 4).

Each event's SSE name is its `kind`, and its data is the model as JSON:

    sources  the context blocks the answer is written from, numbered as the model sees them
    route    the sufficiency check's verdict (S2) and the answer style it chose (D29)
    token    a piece of the answer text, with [n] markers left in
    answer   the parsed answer: sentences, each citing block numbers
    quotes   word-for-word quotes per citation, found after the answer (D27)
    done     per-stage timings and cost; always the last event, also after an error
    error    a stage failed; `done` still follows

A reply that is only the abstention string streams no tokens: `answer` comes with abstained=true
and no sentences. A reply that answers part and then abstains keeps its sentences, as the
judge scored it: abstained=true with sentences means "here is what the documents say; they do
not hold the rest".
`quotes` is skipped when there are no sentences. The server logs every `done` event to the
request log, which the load test report reads.
"""

from typing import Literal

from pydantic import BaseModel

Stage = Literal["retrieve", "s2", "answer", "quotes"]


class Block(BaseModel):
    n: int  # 1-based, as in the [n] markers
    chunk_id: str
    doc_id: str
    title: str
    source: str = ""  # Slack, Jira, Confluence, ...
    author: str = ""
    date: str = ""
    updated: str = ""
    text: str


class Sources(BaseModel):
    kind: Literal["sources"] = "sources"
    blocks: list[Block]


class RouteEvent(BaseModel):
    kind: Literal["route"] = "route"
    verdict: str  # sufficient, partial, versions, candidates, insufficient, or unchecked
    style: Literal["plain", "candidates"]
    note: str = ""


class Token(BaseModel):
    kind: Literal["token"] = "token"
    text: str


class CitedSentence(BaseModel):
    text: str  # without markers
    blocks: list[int]  # cited block numbers; 0 for a number that was never shown


class AnswerEvent(BaseModel):
    kind: Literal["answer"] = "answer"
    sentences: list[CitedSentence]
    abstained: bool


class Quote(BaseModel):
    sentence: int  # 0-based index into AnswerEvent.sentences
    block: int
    quote: str  # empty when none was found
    verified: bool  # found word for word in the block's text


class QuotesEvent(BaseModel):
    kind: Literal["quotes"] = "quotes"
    quotes: list[Quote]


class ErrorEvent(BaseModel):
    kind: Literal["error"] = "error"
    stage: Stage
    message: str


class Done(BaseModel):
    """Milliseconds from the request's start, except the per-stage durations in `ms`.

    ms keys: embed, bm25, knn, rerank, retrieve, context, s2, answer, quotes (only stages that ran).
    s2 and answer overlap: the answers start with S2 (Gate G, A3), so they do not add up.
    ttft_ms: request start to the first answer token sent (or to the abstention).
    answer_ms: request start to the `answer` event, which is what a reader waits for.
    total_ms: request start to this event, quotes included.
    """

    kind: Literal["done"] = "done"
    request_id: str
    question: str
    tag: str = ""  # from the request, so a load test run can be picked out of the log
    verdict: str = ""
    style: str = ""
    abstained: bool | None = None
    ms: dict[str, float] = {}
    ttft_ms: float | None = None
    answer_ms: float | None = None
    total_ms: float
    usd: float = 0.0
    error: str = ""
    trace_id: str = ""  # OpenTelemetry trace id when tracing is on: Jaeger's /trace/<trace_id>


Event = Sources | RouteEvent | Token | AnswerEvent | QuotesEvent | ErrorEvent | Done
