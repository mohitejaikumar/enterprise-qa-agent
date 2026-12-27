"""One question through the whole pipeline, as the app runs it, yielding the events of events.py.

    uv run python -m enterprise_qa.pipeline "How did we fix the login outage?" [--tag manual]
        [--user ben-carter]

1. Retrieve (D20-D25, D34): Claude Haiku writes 2-3 extra queries; the question and each query
   go through BM25 and k-NN top 300, RRF fuses them, rerank-3-lite reads the fused top 300
   (`[retrieval]` in config.toml).
2. Context: the best chunks up to 5,000 tokens (Phase 3), numbered as blocks.
3. S2, the sufficiency check (D29): on "candidates" the answer lists the candidates; on every
   other verdict, and when the check fails, the plain prompt answers (E30's pipeline).
   S2, the plain answer and the candidates answer start at the same time (Gate G, option A3).
   Nothing is shown until S2 has chosen; the other answer is then cancelled, and what it used
   so far is still paid. This takes S2 off the wait for the first token without ever showing
   an answer S2 would not have chosen.
4. The chosen answer streams. Text that could still turn out to be the abstention string is
   held back, so a reader never sees ANSWER_NOT_IN_CONTEXT appear.
5. Quotes (D27): a second call finds a word-for-word quote per citation, after the answer is
   shown. Long answers are split into groups of sentences, one call each, in parallel.

The evaluated pipeline (E30) answered with the plain prompt first and ran S2 on that context
afterwards. Here S2 runs first; the context, prompts and settings are the same.

Every paid call goes through the spend ledger. `done` is always the last event.

With `[tracing] enabled`, each question is one OpenTelemetry trace (tracing.py): `qa.ask`, then
`qa.retrieve`, `qa.context`, S2 and both answer drafts as concurrent `chat` spans, and
`qa.quotes`. Its trace id is in `done` and in the request log.

All of it is async (E33): a request waiting on an API holds no thread, so the server streams
an event without first waiting for a free thread, as a blocking generator would.
"""

import argparse
import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import anthropic

from enterprise_qa import retries, tracing
from enterprise_qa.answering import (
    MAX_PROMPT_TOKENS,
    NO_ANSWER,
    RETRY_WAITS_S,
    Budget,
    max_input_tokens,
    parse_reply,
    worst_case_usd,
)
from enterprise_qa.chunk_eval import fill_budget
from enterprise_qa.chunking import Chunk, load_tokenizer
from enterprise_qa.citing import attach_quotes, attach_request, quote_ok, read_quotes
from enterprise_qa.config import ROOT, Answering, load_config
from enterprise_qa.events import (
    AnswerEvent,
    Block,
    CitedSentence,
    Done,
    ErrorEvent,
    Event,
    Quote,
    QuotesEvent,
    RouteEvent,
    Sources,
    Token,
)
from enterprise_qa.routing import CANDIDATES, PLAIN, VERDICTS, s2_request
from enterprise_qa.schemas import Answer, ContextChunk, Sentence
from enterprise_qa.spend import Ledger

QUOTE_GROUP_CITATIONS = 8  # citations per quote call; E30's slowest quote calls had 20 or more


class Search(Protocol):
    async def __call__(
        self, question: str, user: str | None = None
    ) -> tuple[list[str], dict[str, float], int]: ...


def request_log() -> Path:
    return ROOT / "data" / "logs" / "app-requests.jsonl"


def fields(header: str) -> dict[str, str]:
    return dict(part.split(": ", 1) for part in header.split(" | ") if ": " in part)


def blocks(context: Sequence[ContextChunk], heads: Mapping[str, str]) -> list[Block]:
    out = []
    for n, c in enumerate(context, start=1):
        meta = fields(heads.get(c.doc_id, ""))
        out.append(Block(n=n, chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title,
                         source=meta.get("Source", ""), author=meta.get("Author", ""),
                         date=meta.get("Date", ""), updated=meta.get("Updated", ""),
                         text=c.text))  # fmt: skip
    return out


def cited_sentences(sentences: Sequence[Sentence], context: Sequence[ContextChunk]):
    number = {c.chunk_id: n for n, c in enumerate(context, start=1)}
    return [
        CitedSentence(
            text=s.text,
            blocks=list(dict.fromkeys(number.get(c.chunk_id, 0) for c in s.citations)),
        )
        for s in sentences
    ]


def quote_groups(sentences: Sequence[Sentence], size: int = QUOTE_GROUP_CITATIONS):
    """Consecutive (start, end) ranges of sentences with at most `size` citations each; a
    sentence with more is a group alone."""
    groups, start, count = [], 0, 0
    for i, s in enumerate(sentences):
        n = len(s.citations)
        if count and count + n > size:
            groups.append((start, i))
            start, count = i, 0
        count += n
    if start < len(sentences):
        groups.append((start, len(sentences)))
    return [(a, b) for a, b in groups if any(s.citations for s in sentences[a:b])]


class Holdback:
    """Holds streamed text back while it could still be the abstention string."""

    def __init__(self, marker: str = NO_ANSWER) -> None:
        self.marker, self.pending, self.open = marker, "", False

    def feed(self, text: str) -> str:
        if self.open:
            return text
        self.pending += text
        if self.marker.startswith(self.pending.strip()):
            return ""
        self.open = True
        out, self.pending = self.pending, ""
        return out


class Pipeline:
    def __init__(
        self,
        search: Search,
        chunks: Mapping[str, Chunk],
        heads: Mapping[str, str],
        client: anthropic.AsyncAnthropic,
        settings: Answering,
        budget: Budget,
        log: Path | None = None,
        scope: Callable[[str], Any] | None = None,
    ) -> None:
        self.search, self.chunks, self.heads = search, chunks, heads
        self.client, self.settings, self.budget = client, settings, budget
        self.log = log
        self.scope = scope  # user -> acl.Scope, for opening whole documents (server.py)
        self._log_lock = threading.Lock()

    @classmethod
    async def load(cls, rerank=None) -> "Pipeline":
        """The app's pipeline; `rerank` swaps the reranker (fakes.py, for load tests)."""
        from enterprise_qa.answering import connect_async
        from enterprise_qa.retrieve import AsyncRetriever, Retriever

        retriever = AsyncRetriever(Retriever())
        if rerank is not None:
            retriever.rerank = rerank
        config = load_config()
        settings = config.answering
        price = config.prices[settings.model]
        ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        budget = Budget(ledger, settings.model, price, run="app")
        await retriever.search("warm up")  # first calls open connections; keep them off a reader
        load_tokenizer()  # cuts the last chunk to the context budget
        return cls(retriever.search, retriever.chunks, retriever.heads, connect_async(),
                   settings, budget, request_log(), retriever.scope)  # fmt: skip

    # --- paid calls ---

    async def _call(self, request: dict[str, Any]) -> anthropic.types.Message:
        """A non-streaming call, retried only when the API turned it away."""
        for wait in (*RETRY_WAITS_S, None):
            try:
                return await self.client.messages.create(**request)
            except (anthropic.RateLimitError, anthropic.OverloadedError,
                    anthropic.ServiceUnavailableError) as e:  # fmt: skip
                if wait is None:
                    raise
                wait = max(wait, float(e.response.headers.get("retry-after", 0)))
                retries.note("anthropic", str(request.get("model")), e.status_code, wait)
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def _paid(self, request: dict[str, Any]) -> tuple[anthropic.types.Message, float]:
        """A non-streaming call: the reply and its cost."""
        reserved = worst_case_usd(request, self.budget.price)
        self.budget.reserve(reserved)
        try:
            message = await self._call(request)
        except BaseException:  # turned away, failed or cancelled: what it cost is unknown
            self.budget.release(reserved)
            raise
        usd = self.budget.settle(reserved, message.usage)
        tracing.record_usage(tracing.current(), message, usd)
        return message, usd

    async def _s2(
        self, question: str, context: Sequence[ContextChunk], full: bool = False
    ) -> tuple[str, str, float]:
        """Verdict, note and cost. A failed check is "unchecked", which answers plainly."""
        request = s2_request(question, context, self.heads, self.settings.model,
                             self.settings.effort)  # fmt: skip
        model = self.settings.model
        with tracing.span(f"chat {model}", tracing.CLIENT, **tracing.chat_attrs(model, "s2")) as s:
            verdict, note, usd = await self._s2_call(request, s)
            tracing.set_attrs(s, **{"qa.s2.verdict": verdict})
            # the note is the model's reading of the blocks, so it stays out; the verdict is ours
            summary = {"call": "s2", "blocks": len(context),
                       "chunk_ids": [c.chunk_id for c in context]}  # fmt: skip
            tracing.set_summary(s, {"verdict": verdict}, tracing.with_question(summary, question))
            if full:  # content "all": the whole prompt, and the note S2 wrote
                tracing.set_text(s, tracing.messages(request), {"verdict": verdict, "note": note})
            return verdict, note, usd

    async def _s2_call(self, request: dict[str, Any], span) -> tuple[str, str, float]:
        try:
            message, usd = await self._paid(request)
        except anthropic.APIError as e:
            tracing.fail(span, e)
            return "unchecked", f"check failed: {type(e).__name__}", 0.0
        try:
            if message.stop_reason != "end_turn":
                raise ValueError(f"stop reason {message.stop_reason}")
            data = json.loads("".join(b.text for b in message.content if b.type == "text"))
            if data["verdict"] not in VERDICTS:
                raise ValueError(f"unknown verdict {data['verdict']}")
            return data["verdict"], data.get("note", ""), usd
        except (ValueError, KeyError, TypeError) as e:
            tracing.fail(span, e)
            return "unchecked", f"check failed: {e}", usd

    async def _stream(self, request: dict[str, Any], pieces: asyncio.Queue, streams: list):
        """Put the reply's text pieces on the queue and return the final message. Retries only
        when turned away before any text arrived. Each stream opened is added to `streams`,
        so a cancelled caller can read what was used."""
        for wait in (*RETRY_WAITS_S, None):
            sent = False
            began = time.perf_counter()
            try:
                async with self.client.messages.stream(**request) as stream:
                    streams.append(stream)
                    async for text in stream.text_stream:
                        if not sent:
                            first = time.perf_counter() - began
                            tracing.set_attrs(tracing.current(), **{
                                "gen_ai.response.time_to_first_chunk": first})  # fmt: skip
                        sent = True
                        pieces.put_nowait(("text", text))
                    return await stream.get_final_message()
            except (anthropic.RateLimitError, anthropic.OverloadedError,
                    anthropic.ServiceUnavailableError) as e:  # fmt: skip
                if sent or wait is None:
                    raise
                retries.note("anthropic", str(request.get("model")), e.status_code, wait)
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def _quotes(self, answer: Answer, full: bool = False) -> tuple[list[Quote], float]:
        model = self.settings.model

        async def one(group: tuple[int, int]):
            a, b = group
            part = answer.model_copy(update={"sentences": answer.sentences[a:b]})
            request = attach_request(part, model, self.settings.effort)
            attrs = tracing.chat_attrs(model, "quotes", **{"qa.quotes.sentences": b - a})
            with tracing.span(f"chat {model}", tracing.CLIENT, **attrs) as s:
                message, usd = await self._paid(request)
                if message.stop_reason != "end_turn":
                    return [], usd
                reply = "".join(x.text for x in message.content if x.type == "text")
                found = read_quotes(reply)
                tracing.set_attrs(s, **{"qa.quotes.found": len(found)})
                tracing.set_summary(s, {"quotes_found": len(found)},
                                    {"call": "quotes", "sentences": b - a})  # fmt: skip
                if full:
                    tracing.set_text(s, tracing.messages(request), reply)
            return [q.model_copy(update={"sentence": q.sentence + a}) for q in found], usd

        found, usd = [], 0.0
        for quotes, cost in await asyncio.gather(*map(one, quote_groups(answer.sentences))):
            found += quotes
            usd += cost
        quoted = attach_quotes(answer, found)
        texts = {c.chunk_id: c.text for c in answer.context}
        number = {c.chunk_id: n for n, c in enumerate(answer.context, start=1)}
        out = [
            Quote(
                sentence=i,
                block=number[c.chunk_id],
                quote=c.quote or "",
                verified=quote_ok(c, texts),
            )  # fmt: skip
            for i, s in enumerate(quoted.sentences)
            for c in s.citations
            if c.chunk_id in number
        ]
        return out, usd

    # --- one question ---

    async def ask(
        self, question: str, tag: str = "", user: str | None = None
    ) -> AsyncIterator[Event]:
        """`user` limits the search to what that user may read (acl.py); None searches all."""
        start = time.perf_counter()
        done = Done(request_id=uuid.uuid4().hex[:12], question=question, tag=tag, total_ms=0)
        # Open across this generator's yields, so it is never made current while one is pending
        # (tracing.start); the stages below run inside `tracing.use(root)` blocks instead.
        root = tracing.start("qa.ask", **{
            "qa.request_id": done.request_id, "qa.tag": tag, "qa.user_given": user is not None,
            "langfuse.trace.name": "qa", "langfuse.trace.tags": [tag] if tag else None,
            "langfuse.observation.input": tracing.as_json(question)})  # fmt: skip
        done.trace_id = tracing.trace_id(root)
        full = tracing.full_text(user_given=user is not None)  # content "all" (tracing.py)

        def since() -> float:
            return (time.perf_counter() - start) * 1000

        stage = "retrieve"
        answers: list[Speculative] = []
        try:
            with tracing.use(root):
                with tracing.span("qa.retrieve") as s:
                    if user is None:
                        order, ms, _ = await self.search(question)
                    else:
                        order, ms, _ = await self.search(question, user=user)
                    tracing.set_attrs(s, **{"qa.retrieve.chunks": len(order)})
                    tracing.set_io(s, input=question)
                    tracing.set_summary(s, {"chunks": len(order), "top": order[:10]})
                done.ms.update({k: v for k, v in ms.items() if k != "total"})
                done.ms["retrieve"] = ms.get("total", since())
                t = time.perf_counter()
                with tracing.span("qa.context") as s:
                    taken = fill_budget((self.chunks[c] for c in order),
                                        self.settings.context_tokens)  # fmt: skip
                    context = [ContextChunk(chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title,
                                            text=c.text) for c in taken]  # fmt: skip
                    tracing.set_attrs(s, **{"qa.context.blocks": len(context)})
                    tracing.set_summary(
                        s, {"blocks": len(context), "chunk_ids": [c.chunk_id for c in context],
                            "budget_tokens": self.settings.context_tokens},
                        {"candidates": len(order)})  # fmt: skip
                    if full:  # the blocks the model reads, with their text
                        tracing.set_text(s, None, [
                            {"chunk_id": c.chunk_id, "title": c.title, "text": c.text}
                            for c in context])  # fmt: skip
                done.ms["context"] = (time.perf_counter() - t) * 1000
            yield Sources(blocks=blocks(context, self.heads))

            stage = "s2"
            requests = [
                style.build(question, context, self.settings) for style in (PLAIN, CANDIDATES)
            ]
            for request in requests:
                if (bound := max_input_tokens(request)) > MAX_PROMPT_TOKENS:
                    raise ValueError(f"prompt of up to {bound} tokens is too large")
            t = time.perf_counter()
            with tracing.use(root):  # the three tasks copy this context: children of qa.ask
                check = asyncio.create_task(self._s2(question, context, full))
                answers = [Speculative(self, request, name, full)
                           for request, name in zip(requests, ("plain", "candidates"),
                                                    strict=True)]  # fmt: skip
            plain, candidates = answers
            try:
                verdict, note, usd = await check
                done.ms["s2"] = (time.perf_counter() - t) * 1000
                done.usd += usd
                chosen, other = (
                    (candidates, plain) if verdict == "candidates" else (plain, candidates)
                )
                other.cancel()
                done.verdict = verdict
                done.style = "candidates" if chosen is candidates else "plain"
                yield RouteEvent(verdict=verdict, style=done.style, note=note)

                stage = "answer"
                async for event in self._answer(chosen, context, done, since, root):
                    yield event
            finally:  # also when the reader leaves: stop what still runs, without waiting here
                check.cancel()
                for answer in answers:
                    answer.cancel()
        except Exception as e:  # noqa: BLE001 - every failure becomes an event, then done
            done.error = f"{stage}: {type(e).__name__}: {e}"
            tracing.fail(root, e)
            yield ErrorEvent(stage=stage, message=f"{type(e).__name__}: {e}")
        except SystemExit as e:  # the spend checks exit when a cap would be passed
            done.error = f"{stage}: {e}"
            tracing.fail(root, e)
            yield ErrorEvent(stage=stage, message=str(e))
        except BaseException:  # the reader left (GeneratorExit) or the task was cancelled
            tracing.set_attrs(root, **{"qa.abandoned": True})
            root.end()
            raise
        if answers:  # each settles its own cost as it ends
            await asyncio.gather(*(a.task for a in answers), return_exceptions=True)
            done.usd += sum(a.usd for a in answers)
        done.total_ms = since()
        tracing.set_attrs(root, **{
            "qa.verdict": done.verdict or None, "qa.style": done.style or None,
            "qa.abstained": done.abstained, "qa.usd": done.usd, "qa.ttft_ms": done.ttft_ms,
            "qa.total_ms": done.total_ms, "qa.error": done.error or None})  # fmt: skip
        root.end()
        self._write(done)
        yield done

    async def _answer(
        self, chosen: "Speculative", context, done: Done, since, root=tracing.INVALID_SPAN
    ) -> AsyncIterator[Event]:
        hold = Holdback()
        async for text in chosen.read():
            if out := hold.feed(text):
                if done.ttft_ms is None:
                    done.ttft_ms = since()
                yield Token(text=out)
        done.ms["answer"] = (time.perf_counter() - chosen.started) * 1000
        message = chosen.message
        if message is None or message.stop_reason != "end_turn":
            raise RuntimeError(f"answer stopped: {message and message.stop_reason}")
        reply = "".join(b.text for b in message.content if b.type == "text")
        sentences, abstained = parse_reply(reply, context)
        done.abstained = abstained
        tracing.set_io(root, output=" ".join(s.text for s in sentences))  # the final answer
        if done.ttft_ms is None:
            done.ttft_ms = since()
        done.answer_ms = since()
        yield AnswerEvent(sentences=cited_sentences(sentences, context), abstained=abstained)
        if not any(s.citations for s in sentences):
            return

        done.ms["quotes"] = 0.0
        t = time.perf_counter()
        answer = Answer(question_id=done.request_id, sentences=sentences, abstained=False,
                        context=list(context), model=self.settings.model, input_tokens=0,
                        output_tokens=0, usd=0.0, latency_ms=0.0)  # fmt: skip
        try:
            with tracing.use(root), tracing.span("qa.quotes") as s:
                quotes, usd = await self._quotes(answer, chosen.full)
                tracing.set_attrs(s, **{"qa.quotes.count": len(quotes)})
                tracing.set_summary(s, {"quotes": len(quotes)},
                                    {"sentences": len(sentences)})  # fmt: skip
                if chosen.full:
                    tracing.set_text(s, [x.text for x in sentences],
                                     [q.model_dump() for q in quotes])  # fmt: skip
        finally:
            done.ms["quotes"] = (time.perf_counter() - t) * 1000
        done.usd += usd
        yield QuotesEvent(quotes=quotes)

    def _write(self, done: Done) -> None:
        if self.log is None:
            return
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self._log_lock, self.log.open("a") as f:
            f.write(done.model_dump_json() + "\n")


class Speculative:
    """One answer streaming in its own task, to be read or cancelled (Gate G, A3).

    Pieces go through a queue and end with ("end", message) or ("error", exception).
    Cancelling the task closes the stream at once. The answer still pays what it used, read
    from the message so far; that can miss thinking and text tokens not yet counted, so the
    cost of a cancelled answer is a lower bound.
    """

    def __init__(
        self, pipeline: Pipeline, request: dict[str, Any], name: str = "plain", full: bool = False
    ) -> None:
        self.pipeline, self.request, self.name = pipeline, request, name
        self.full = full  # content "all": the span carries the prompt and the draft text
        self.pieces: asyncio.Queue = asyncio.Queue()
        self.streams: list = []
        self.message = None
        self.message_seen = None  # the final message as the task got it, for its span
        self.failure: BaseException | None = None  # passed on to the reader
        self.usd = 0.0
        self.started = time.perf_counter()
        self.task = asyncio.create_task(self._run())

    def cancel(self) -> None:
        self.task.cancel()

    def _used(self):
        for stream in reversed(self.streams):
            try:
                return stream.current_message_snapshot.usage
            except AssertionError:  # no message started on this stream yet
                continue
        return None

    def _text(self) -> str:
        """The draft's text so far, from the last stream's snapshot."""
        for stream in reversed(self.streams):
            try:
                content = stream.current_message_snapshot.content
            except AssertionError:
                continue
            return "".join(b.text for b in content if getattr(b, "type", "") == "text")
        return ""

    async def _run(self) -> None:
        """One `chat` span per draft, a child of whatever was current when the task was made
        (qa.ask); the draft S2 did not choose ends with qa.cancelled = true, not an error."""
        model = str(self.request.get("model"))
        attrs = tracing.chat_attrs(model, "answer", **{"qa.answer.style": self.name})
        with tracing.span(f"chat {model}", tracing.CLIENT, **attrs) as s:
            try:
                await self._draft()
            except asyncio.CancelledError:
                tracing.set_attrs(s, **{"qa.cancelled": True, "qa.usd": self.usd,
                                        "gen_ai.usage.cost": self.usd})  # fmt: skip
                tracing.set_summary(s, {"cancelled": True, "reason": "S2 chose the other draft"},
                                    {"call": "answer", "style": self.name})  # fmt: skip
                if self.full:  # what it wrote before it was stopped
                    tracing.set_text(s, tracing.messages(self.request),
                                     {"cancelled": True, "text_so_far": self._text()})  # fmt: skip
                if (usage := self._used()) is not None:
                    tracing.set_attrs(
                        s,
                        **{
                            "gen_ai.usage.input_tokens": usage.input_tokens,
                            "gen_ai.usage.output_tokens": usage.output_tokens,
                        },
                    )
                raise
            tracing.set_attrs(s, **{"qa.cancelled": False})
            tracing.record_usage(s, self.message_seen, self.usd)
            message = self.message_seen
            # the chosen draft's text is the final answer, which is on qa.ask; here, its shape
            tracing.set_summary(s, {"cancelled": False,
                                    "stop_reason": getattr(message, "stop_reason", None),
                                    "output_tokens": getattr(getattr(message, "usage", None),
                                                             "output_tokens", None)},
                                {"call": "answer", "style": self.name})  # fmt: skip
            if self.full:
                text = "".join(b.text for b in getattr(message, "content", None) or []
                               if b.type == "text")  # fmt: skip
                tracing.set_text(s, tracing.messages(self.request), text)
            if self.failure is not None:
                tracing.fail(s, self.failure)

    async def _draft(self) -> None:
        budget = self.pipeline.budget
        reserved = worst_case_usd(self.request, budget.price)
        try:
            budget.reserve(reserved)
        except (Exception, SystemExit) as e:  # e.g. the spend cap; the reader raises it
            self.failure = e
            self.pieces.put_nowait(("error", e))
            return
        settled = False
        try:
            message = await self.pipeline._stream(self.request, self.pieces, self.streams)
            self.message_seen = message
            self.usd = budget.settle(reserved, message.usage)
            settled = True
            self.pieces.put_nowait(("end", message))
        except asyncio.CancelledError:
            if (usage := self._used()) is not None:
                self.usd = budget.settle(reserved, usage)
                settled = True
            raise
        except Exception as e:  # noqa: BLE001 - passed on to the reader
            self.failure = e
            self.pieces.put_nowait(("error", e))
        finally:
            if not settled:  # turned away, failed, or cancelled before any message started
                budget.release(reserved)

    async def read(self) -> AsyncIterator[str]:
        """Yield the text pieces; the final message is then in `self.message`."""
        while True:
            kind, value = await self.pieces.get()
            if kind == "text":
                yield value
            elif kind == "end":
                self.message = value
                return
            else:
                raise value


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="Ask one question through the app's pipeline")
    cli.add_argument("question")
    cli.add_argument("--tag", default="cli")
    cli.add_argument("--user", help="search only what this user may read (acl.py)")
    args = cli.parse_args(argv)
    if args.user and not load_config().acl.enabled:
        cli.error("permissions are off: set enabled = true under [acl] in config.toml")

    async def run() -> None:
        pipeline = await Pipeline.load()
        tracing.setup()  # one trace for the question when [tracing] enabled
        async for event in pipeline.ask(args.question, args.tag, args.user):
            if isinstance(event, Token):
                print(event.text, end="", flush=True)
            elif isinstance(event, Sources):
                print(f"[{len(event.blocks)} blocks]")
            else:
                print(f"\n{event.model_dump_json(exclude={'sentences', 'quotes'})}")

    try:
        asyncio.run(run())
    finally:
        tracing.shutdown()


if __name__ == "__main__":
    main()
