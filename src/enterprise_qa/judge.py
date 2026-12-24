"""LLM judge: score generated answers and check the judge itself against human labels.

Official metrics, with the benchmark's own prompts (averaged over all questions, abstentions
included; an unanswerable question has a gold answer that asks for an admission of missing
information, so "I don't know" is judged correct there and incorrect elsewhere):
- correctness: share of answers aligned with the gold answer.
- completeness: share of the question's answer facts contained in the answer, one call per fact.
- combined: completeness where the answer is correct, otherwise 0.

Our metrics, on answers that did not use the abstention marker. Shares are pooled over all
answers, and intervals resample questions. Every sentence gets one verdict against the context:
- a claim states something checkable, and is supported or unsupported as a whole.
- an absence statement only says the context lacks something, and is true or false of the context.
- everything else, such as a heading or the lead-in "The triggers include:", makes no claim.

- faithfulness: share of claims and absence statements that are right given the context the model
  saw. A claim with any unsupported part is unsupported.
- citation precision: of all (sentence, citation) pairs on claims, the share where the cited chunk
  by itself supports the sentence at least in part and nothing in it contradicts the sentence.
  A citation of an unknown chunk, or with a quote that is not word for word in it, fails without
  a call, on any sentence.
- citation recall: share of claims fully supported by their valid cited chunks taken together.
  A claim without a citation is a miss. No chunk can prove an absence, so those are left out.

Where a false "the context does not say X" shows up: if X was in the context, it lowers
faithfulness. If retrieval missed X, the sentence is true of what the model saw, so it lowers
correctness and completeness instead, and the answer is counted below as partial or declined.

Refusals: the marker (Answer.abstained) misses refusals written as prose, so the judge also reads
the question and answer alone and says whether the answer is full, partial (admits that part of
what was asked is missing) or declines. The report shows these apart from the marker. Claims in
a prose refusal are still judged, because the reader sees them.

When a sentence needs several citations together, each one is "partial" and counts as precise,
and the sentence counts for recall only if the chunks together support all of it. ALCE
(arXiv 2305.14627) defines recall the same way, over all sentences. Its precision is stricter: a
citation scores only if its sentence has recall 1, and a citation that does not fully support
the sentence alone fails when the other citations suffice without it. We credit partial support
in both cases.

A failed, refused, truncated or malformed call is an error: counted, and left out of the average.

    uv run python -m enterprise_qa.judge run     ANSWERS --model M [--limit N] [--dry-run]
    uv run python -m enterprise_qa.judge submit  ANSWERS --model M [--limit N] [--dry-run]
    uv run python -m enterprise_qa.judge collect
    uv run python -m enterprise_qa.judge report  ANSWERS --model M [--limit N]
    uv run python -m enterprise_qa.judge export-labels ANSWERS --out LABELS.md
    uv run python -m enterprise_qa.judge agree   LABELS.md JUDGEMENTS.jsonl
"""

import argparse
import fcntl
import hashlib
import json
import math
import random
import re
import sys
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, get_args
from uuid import uuid4

import openai
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError

from enterprise_qa import judge_prompts as prompts
from enterprise_qa.config import ROOT, Price, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.retrieval_metrics import Estimate, percentile
from enterprise_qa.schemas import Answer, Question, QuestionType
from enterprise_qa.spend import Ledger

PROVIDER = "openai"
EFFORT = "low"  # supported by all three candidates, whose defaults differ
SINGLE_MAX_OUTPUT = 1_500  # reasoning tokens count towards these limits
LIST_MAX_OUTPUT, LIST_MAX_OUTPUT_PER_ITEM = 2_500, 150
# These models charge extra for prompt-cache writes unless caching is set to explicit.
PAID_CACHE_WRITES = {"gpt-6-luna", "gpt-6.1-terra"}
LONG_PROMPT_TOKENS = 272_000  # above this, input costs 2x and output 1.5x
HIDDEN_PROMPT_TOKENS = 500  # allowance for tokens the API adds around a request
WORKERS = 8
BATCH_MAX_REQUESTS, BATCH_MAX_BYTES = 50_000, 200_000_000
BATCH_DONE = {"completed", "expired", "cancelled", "failed"}
UNRESOLVED_WAIT = timedelta(minutes=10)

# Assumptions used only for the dry-run estimate, until a pilot measures them.
EST_BYTES_PER_TOKEN = 3.5
EST_SINGLE_OUTPUT, EST_LIST_OUTPUT, EST_LIST_OUTPUT_PER_ITEM = 250, 200, 80

ABSTENTION_TEXT = "The available documents do not contain the answer to this question."
NOT_JUDGED = "not judged yet"
UNANSWERABLE: QuestionType = "info_not_found"

CallKind = Literal[
    "correctness", "fact", "outcome", "faithfulness", "citations", "context", "relevance"
]  # fmt: skip
SentenceVerdict = Literal[
    "supported", "unsupported", "absence_true", "absence_false", "no_claim"
]  # fmt: skip
CLAIMS = ("supported", "unsupported")
ABSENCES = ("absence_true", "absence_false")
# "invalid" is decided in code. "no_claim" marks a citation on a sentence that makes no claim.
PairVerdict = Literal["full", "partial", "none", "contradicts", "invalid", "no_claim"]
Outcome = Literal["marker", "declined", "partial", "full", "empty"]
JUDGED = ("declined", "partial", "full")  # outcomes that come from the judge
METRICS = {  # metric name to the calls it needs
    "correctness": ("correctness",),
    "completeness": ("fact",),
    "combined": ("correctness", "fact"),
    "faithfulness": ("faithfulness",),
    "citation_precision": ("faithfulness", "citations"),
    "citation_recall": ("faithfulness", "citations"),
}


class JudgeError(Exception):
    """A judge call that gave no usable verdict."""


# --- What the judge returns. Field order puts the reason before the verdict. ---


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CorrectnessOutput(_Output):
    reason: str
    aligned: Literal["yes", "no"]


class FactOutput(_Output):
    reason: str
    contained: Literal["yes", "no"]


class OutcomeOutput(_Output):
    reason: str
    outcome: Literal["full", "partial", "declined"]


class SentenceItem(_Output):
    id: str
    reason: str
    verdict: SentenceVerdict


class FaithfulnessOutput(_Output):
    sentences: list[SentenceItem]


class PairItem(_Output):
    id: str
    reason: str
    verdict: Literal["full", "partial", "none", "contradicts"]


class GroupItem(_Output):
    id: str
    reason: str
    verdict: Literal["full", "not_full"]


class CitationsOutput(_Output):
    pairs: list[PairItem]
    groups: list[GroupItem]


class ContextItem(_Output):
    id: str
    reason: str
    verdict: Literal["found", "missing"]


class ContextOutput(_Output):
    facts: list[ContextItem]


class RelevanceItem(_Output):
    id: str
    reason: str
    verdict: Literal["relevant", "not_relevant"]


class RelevanceOutput(_Output):
    passages: list[RelevanceItem]


OUTPUTS: dict[CallKind, type[_Output]] = {
    "correctness": CorrectnessOutput,
    "fact": FactOutput,
    "outcome": OutcomeOutput,
    "faithfulness": FaithfulnessOutput,
    "citations": CitationsOutput,
    "context": ContextOutput,  # used by context_recall.py
    "relevance": RelevanceOutput,  # used by context_precision.py
}


# --- Calls ---


class Call(BaseModel):
    """One request to the judge. The same body is used live and in a batch."""

    kind: CallKind
    ids: tuple[str, ...] = ()  # items that must each get exactly one verdict
    body: dict[str, Any]

    @cached_property
    def key(self) -> str:
        """Cache key: judge model, settings, prompt and input are all in the body."""
        text = json.dumps([prompts.PROMPT_VERSION, self.kind, self.body], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    @property
    def model(self) -> str:
        return self.body["model"]

    @cached_property
    def body_bytes(self) -> int:
        return len(json.dumps(self.body, ensure_ascii=False).encode())

    def estimated_tokens(self) -> tuple[int, int]:
        output = EST_LIST_OUTPUT + EST_LIST_OUTPUT_PER_ITEM * len(self.ids)
        return round(
            self.body_bytes / EST_BYTES_PER_TOKEN
        ), output if self.ids else EST_SINGLE_OUTPUT

    def worst_tokens(self) -> tuple[int, int]:
        """A token is at least one byte, so the body size bounds the input tokens."""
        return self.body_bytes + HIDDEN_PROMPT_TOKENS, self.body["max_output_tokens"]


class Pair(BaseModel):
    """One citation of one sentence. A problem makes it invalid without asking the judge."""

    id: str  # S2-C1 is the first citation of the second sentence
    sentence: str
    chunk_id: str
    problem: str | None = None


def answer_hash(answer: Answer) -> str:
    """Identifies the judged content, so labels and verdicts of another answer never match."""
    content = answer.model_dump_json(include={"question_id", "sentences", "abstained", "context"})
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def answer_text(answer: Answer) -> str:
    """The text a reader sees. The benchmark also removes document ids from it."""
    text = re.sub(r" {2,}", " ", re.sub(r"dsid_[a-f0-9]{20,32}", "", answer.text)).strip()
    return text or (ABSTENTION_TEXT if answer.abstained else "")


def citation_pairs(answer: Answer) -> list[Pair]:
    chunks = {c.chunk_id: c.text for c in answer.context}
    if len(chunks) != len(answer.context):
        raise ValueError(f"question {answer.question_id}: duplicate chunk ids in the context")
    pairs = []
    for s, sentence in enumerate(answer.sentences, start=1):
        for c, citation in enumerate(sentence.citations, start=1):
            problem = None
            if citation.chunk_id not in chunks:
                problem = "the cited chunk was not in the context"
            elif citation.quote is not None and (
                not citation.quote.strip() or citation.quote not in chunks[citation.chunk_id]
            ):
                problem = "the quote is not word for word in the cited chunk"
            pairs.append(
                Pair(id=f"S{s}-C{c}", sentence=f"S{s}", chunk_id=citation.chunk_id, problem=problem)
            )
    return pairs


def _judged_pairs(pairs: Iterable[Pair]) -> dict[tuple[str, str], str]:
    """(sentence, chunk) to the id it is judged under. Repeated citations share one verdict."""
    judged: dict[tuple[str, str], str] = {}
    for pair in pairs:
        if not pair.problem:
            judged.setdefault((pair.sentence, pair.chunk_id), pair.id)
    return judged


def _chunks_by_sentence(judged: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    chunks: dict[str, list[str]] = {}
    for sentence, chunk_id in judged:
        chunks.setdefault(sentence, []).append(chunk_id)
    return chunks


def request(model: str, kind: CallKind, prompt: str, ids: tuple[str, ...] = ()) -> Call:
    limit = LIST_MAX_OUTPUT + LIST_MAX_OUTPUT_PER_ITEM * len(ids) if ids else SINGLE_MAX_OUTPUT
    body: dict[str, Any] = {
        "model": model,
        "instructions": prompts.RULES,
        "input": prompt,
        "reasoning": {"effort": EFFORT},
        "max_output_tokens": limit,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": kind,
                "strict": True,
                "schema": OUTPUTS[kind].model_json_schema(),
            }
        },
    }
    if model in PAID_CACHE_WRITES:
        body["prompt_cache_options"] = {"mode": "explicit"}
    return Call(kind=kind, ids=ids, body=body)


def _unfenced(text: str) -> str:
    """Keep text inside the benchmark prompts' ``` fences from closing them."""
    return text.replace("```", "'''")


def build_calls(
    answer: Answer, question: Question, model: str, official: bool = True, citations: bool = True,
    facts: bool = True, outcome: bool | None = None,
) -> dict[str, Call]:  # fmt: skip
    """Every call this answer needs, by name. An empty answer fails without a call.

    official=True, facts=False asks for correctness alone (the answer regression suite).
    outcome defaults to citations; outcome=True with citations=False asks whether the answer
    is full, partial or declines without judging its sentences (refusal studies).
    """
    calls: dict[str, Call] = {}
    text = _unfenced(answer_text(answer))
    if (citations if outcome is None else outcome) and text and not answer.abstained:
        data = {"question": question.question, "answer": text}
        prompt = prompts.OUTCOME.format(data=json.dumps(data, ensure_ascii=False))
        calls["outcome"] = request(model, "outcome", prompt)
    if official and text:
        prompt = prompts.CORRECTNESS.format(
            query=_unfenced(question.question),
            gold_answer=_unfenced(question.gold_answer),
            candidate_answer=text,
        )
        calls["correctness"] = request(model, "correctness", prompt)
        for i, fact in enumerate(question.answer_facts if facts else (), start=1):
            prompt = prompts.FACT.format(answer=text, statement=_unfenced(fact))
            calls[f"fact {i}"] = request(model, "fact", prompt)
    if not citations or answer.abstained or not answer.sentences:
        return calls

    # Order by content and use neutral labels, so the judge cannot see retrieval ranks.
    context = sorted(answer.context, key=lambda c: hashlib.sha256(c.text.encode()).hexdigest())
    label = {c.chunk_id: f"D{i}" for i, c in enumerate(context, start=1)}
    documents = [{"id": label[c.chunk_id], "title": c.title, "text": c.text} for c in context]
    shown: dict[str, Any] = {
        "question": question.question,
        "documents": documents,
        "sentences": [
            {"id": f"S{i}", "text": s.text} for i, s in enumerate(answer.sentences, start=1)
        ],
    }
    calls["faithfulness"] = request(
        model,
        "faithfulness",
        prompts.FAITHFULNESS.format(data=json.dumps(shown, ensure_ascii=False)),
        tuple(s["id"] for s in shown["sentences"]),
    )

    judged = _judged_pairs(citation_pairs(answer))
    if judged:
        cited = {label[chunk_id] for _, chunk_id in judged}
        groups = {s: chunks for s, chunks in _chunks_by_sentence(judged).items() if len(chunks) > 1}
        shown["documents"] = [d for d in documents if d["id"] in cited]
        shown["pairs"] = [
            {"id": id_, "sentence": sentence, "document": label[chunk_id]}
            for (sentence, chunk_id), id_ in judged.items()
        ]
        shown["groups"] = [
            {"id": s, "sentence": s, "documents": sorted(label[c] for c in chunks)}
            for s, chunks in groups.items()
        ]
        calls["citations"] = request(
            model,
            "citations",
            prompts.CITATIONS.format(data=json.dumps(shown, ensure_ascii=False)),
            (*judged.values(), *groups),
        )
    return calls


def parse_output(call: Call, text: str) -> _Output:
    """Validate the judge's JSON. Every submitted item needs exactly one verdict."""
    try:
        output = OUTPUTS[call.kind].model_validate_json(text)
    except ValidationError as e:
        raise JudgeError(f"malformed verdict: {e.errors()[0]['msg']}") from e
    returned: list[str] = []
    if isinstance(output, FaithfulnessOutput):
        returned = [item.id for item in output.sentences]
    elif isinstance(output, ContextOutput):
        returned = [item.id for item in output.facts]
    elif isinstance(output, RelevanceOutput):
        returned = [item.id for item in output.passages]
    elif isinstance(output, CitationsOutput):
        returned = [item.id for item in (*output.pairs, *output.groups)]
        if any("-C" not in p.id for p in output.pairs) or any("-C" in g.id for g in output.groups):
            raise JudgeError("pairs and groups are mixed up")
    if Counter(returned) != Counter(call.ids):
        raise JudgeError(
            f"{len(returned)} verdicts for {len(call.ids)} items, "
            f"missing {sorted(set(call.ids) - set(returned))}, "
            f"unknown {sorted(set(returned) - set(call.ids))}"
        )
    return output


def response_text(response: Mapping[str, Any]) -> str:
    """Text of a Responses API result, which has the same shape live and in batch files."""
    if response.get("status") != "completed":
        detail = response.get("incomplete_details") or response.get("error") or {}
        why = detail.get("reason") or detail.get("message") or "no reason given"
        raise JudgeError(f"response {response.get('status')}: {why}")
    text = ""
    for item in response.get("output") or []:
        for part in (item.get("content") or []) if item.get("type") == "message" else []:
            if part["type"] == "refusal":
                raise JudgeError(f"refused: {part['refusal']}")
            if part["type"] == "output_text":
                text += part["text"]
    if not text:
        raise JudgeError("empty response")
    return text


# --- Cost, cache and transport ---


def call_usd(price: Price, input_tokens: float, output_tokens: int, batch: bool) -> float:
    if input_tokens > LONG_PROMPT_TOKENS:
        price = price.model_copy(update={"input": price.input * 2, "output": price.output * 1.5})
    return price.usd(math.ceil(input_tokens), output_tokens, batch)


def worst_usd(calls: Iterable[Call], batch: bool) -> float:
    prices = load_config().prices
    return sum(call_usd(prices[c.model], *c.worst_tokens(), batch) for c in calls)


class Entry(BaseModel):
    """What came back for one call: usable output text, or the reason there is none."""

    key: str
    kind: CallKind
    model: str
    output: str | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens
    usd: float = 0.0


class Cache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, key: str) -> Path:
        return self.directory / "calls" / key[:2] / f"{key}.json"

    def get(self, call: Call) -> Entry | None:
        path = self._path(call.key)
        return Entry.model_validate_json(path.read_text()) if path.exists() else None

    def put(self, entry: Entry) -> None:
        _write(self._path(entry.key), entry.model_dump_json())

    def verdict(self, call: Call) -> _Output:
        entry = self.get(call)
        if entry is None:
            raise JudgeError(NOT_JUDGED)
        if entry.output is None:
            raise JudgeError(entry.error or "unknown error")
        return parse_output(call, entry.output)

    def needs(self, call: Call) -> bool:
        """True for calls never made and for calls that ended in an error."""
        entry = self.get(call)
        return entry is None or entry.output is None


def _write(path: Path, text: str) -> None:
    """Replace the file in one step, so a crash cannot leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def to_entry(call: Call, response: Mapping[str, Any], batch: bool) -> Entry:
    """Check a response and price it. A bad verdict is an error but still costs money."""
    entry = Entry(key=call.key, kind=call.kind, model=call.model)
    if usage := response.get("usage"):
        writes = (usage.get("input_tokens_details") or {}).get("cache_write_tokens") or 0
        entry.input_tokens, entry.output_tokens = usage["input_tokens"], usage["output_tokens"]
        price = load_config().prices[call.model]
        billed = entry.input_tokens + 0.25 * writes  # a cache write costs 1.25x normal input
        entry.usd = call_usd(price, billed, entry.output_tokens, batch)
    try:
        text = response_text(response)
        parse_output(call, text)
        entry.output = text
    except JudgeError as e:
        entry.error = str(e)
    return entry


def run_live(
    calls: Sequence[Call], client: Any, cache: Cache, ledger: Ledger, *, run: str,
    reserved_usd: float = 0.0, workers: int | None = None,
) -> None:  # fmt: skip
    """Make the calls in parallel. Stops before a call that could pass the spend cap."""
    lock = threading.Lock()
    in_flight = 0.0

    def make(call: Call) -> None:
        nonlocal in_flight
        worst = worst_usd([call], batch=False)
        with lock:
            ledger.check(PROVIDER, reserved_usd + in_flight + worst)
            in_flight += worst
        entry = Entry(key=call.key, kind=call.kind, model=call.model, usd=worst)
        try:
            entry = to_entry(call, client.responses.create(**call.body).to_dict(), batch=False)
        except openai.APIError as e:
            status = getattr(e, "status_code", None)
            if status in (401, 403, 404):
                entry.usd = 0.0
                raise  # every other call would fail the same way
            if status is not None and status < 500:
                entry.usd = 0.0  # rejected before any work; other failures may still be billed
            entry.error = f"{type(e).__name__}: {status or 'no response'}"
        finally:
            with lock:
                in_flight -= worst
                if entry.usd:
                    ledger.record(
                        provider=PROVIDER, model=call.model, run=run, usd=entry.usd,
                        input_tokens=entry.input_tokens, output_tokens=entry.output_tokens,
                    )  # fmt: skip
        cache.put(entry)

    with ThreadPoolExecutor(workers or WORKERS) as pool:
        futures = [pool.submit(make, call) for call in calls]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


class Batch(BaseModel):
    """A submission, saved before it is sent so that no crash can lead to paying twice."""

    run_id: str
    batch_id: str | None = None  # None until OpenAI confirms the batch
    created_at: datetime
    worst_usd: float
    calls: list[Call]
    collected: bool = False


class Batches:
    def __init__(self, client: Any, cache: Cache, ledger: Ledger) -> None:
        self.client, self.cache, self.ledger = client, cache, ledger
        self.directory = cache.directory / "batches"

    def _path(self, batch: Batch) -> Path:
        return self.directory / f"{batch.run_id}.json"

    def _save(self, batch: Batch) -> None:
        _write(self._path(batch), batch.model_dump_json())

    def pending(self) -> list[Batch]:
        saved = [Batch.model_validate_json(p.read_text()) for p in self.directory.glob("*.json")]
        return sorted((b for b in saved if not b.collected), key=lambda b: b.created_at)

    def submit(self, calls: Sequence[Call]) -> Batch:
        lines = [
            json.dumps(
                {"custom_id": c.key, "method": "POST", "url": "/v1/responses", "body": c.body}
            )
            for c in calls
        ]
        data = "\n".join(lines).encode()
        if len(calls) > BATCH_MAX_REQUESTS or len(data) > BATCH_MAX_BYTES:
            raise ValueError("too large for one batch, use --limit")
        batch = Batch(
            run_id=uuid4().hex, created_at=datetime.now(UTC), calls=list(calls),
            worst_usd=worst_usd(calls, batch=True),
        )  # fmt: skip
        self.ledger.check(PROVIDER, sum(b.worst_usd for b in self.pending()) + batch.worst_usd)
        file = self.client.files.create(file=(f"{batch.run_id}.jsonl", data), purpose="batch")
        self._save(batch)
        try:
            remote = self.client.batches.create(
                input_file_id=file.id, endpoint="/v1/responses", completion_window="24h",
                metadata={"run_id": batch.run_id},
            )  # fmt: skip
        except openai.APIStatusError as e:
            if e.status_code < 500:
                self._path(batch).unlink()  # rejected, so nothing was created
            raise
        batch.batch_id = remote.id
        self._save(batch)
        return batch

    def recover(self) -> None:
        """Settle submissions that stopped before OpenAI's batch id was saved."""
        for batch in [b for b in self.pending() if b.batch_id is None]:
            for remote in self.client.batches.list(limit=100):
                if (remote.metadata or {}).get("run_id") == batch.run_id:
                    batch.batch_id = remote.id
                    self._save(batch)
                    break
                if remote.created_at < (batch.created_at - timedelta(hours=1)).timestamp():
                    break
            if batch.batch_id is None:
                if datetime.now(UTC) - batch.created_at < UNRESOLVED_WAIT:
                    raise ValueError("a submission was interrupted just now, retry in 10 minutes")
                self._path(batch).unlink()

    def collect(self) -> Iterator[str]:
        """Fetch every finished batch, record its cost once, and yield one status line each."""
        self.recover()
        for batch in self.pending():
            remote = self.client.batches.retrieve(batch.batch_id)
            if remote.status not in BATCH_DONE:
                counts = remote.request_counts
                done = f", {counts.completed} of {counts.total} done" if counts else ""
                yield f"{batch.batch_id}: {remote.status}{done}"
                continue
            entries = self._entries(batch, remote)
            self._record(batch, entries)
            for entry in entries:
                self.cache.put(entry)
            batch.collected = True
            self._save(batch)
            errors = sum(e.error is not None for e in entries)
            usd = sum(e.usd for e in entries)
            summary = f"{len(entries)} calls, {errors} errors, ${usd:.4f}"
            yield f"{batch.batch_id}: {remote.status}, {summary}"

    def _entries(self, batch: Batch, remote: Any) -> list[Entry]:
        results: dict[str, dict[str, Any]] = {}
        for file_id in (remote.output_file_id, remote.error_file_id):
            if file_id:
                for line in self.client.files.content(file_id).text.split("\n"):
                    if line.strip():
                        result = json.loads(line)
                        results[result["custom_id"]] = result
        failures = getattr(remote.errors, "data", None) or []
        missing = failures[0].message if failures else f"no result, batch {remote.status}"
        entries = []
        for call in batch.calls:
            result = results.get(call.key, {})
            response = result.get("response") or {}
            if response.get("status_code") == 200:
                entries.append(to_entry(call, response["body"], batch=True))
                continue
            error = result.get("error") or (response.get("body") or {}).get("error") or {}
            message = error.get("message") or missing
            entries.append(Entry(key=call.key, kind=call.kind, model=call.model, error=message))
        return entries

    def _record(self, batch: Batch, entries: list[Entry]) -> None:
        run = f"judge batch {batch.batch_id}"
        path = self.ledger.path
        lines = path.read_text().splitlines() if path.exists() else []
        if any(json.loads(line)["run"] == run for line in lines if line):
            return  # an earlier collect stopped after recording the cost
        self.ledger.record(
            provider=PROVIDER, model=batch.calls[0].model, run=run,
            input_tokens=sum(e.input_tokens for e in entries),
            output_tokens=sum(e.output_tokens for e in entries),
            usd=sum(e.usd for e in entries),
        )  # fmt: skip


# --- Verdicts of one answer ---


class JudgedFact(BaseModel):
    fact: str
    contained: bool | None  # None after an error
    reason: str = ""


class JudgedSentence(BaseModel):
    id: str
    text: str
    verdict: SentenceVerdict | None
    reason: str = ""
    citations_suffice: bool | None  # its cited chunks together support all of it
    citations_reason: str = ""


class JudgedPair(BaseModel):
    id: str
    sentence: str
    chunk_id: str
    verdict: PairVerdict | None
    reason: str = ""

    @property
    def good(self) -> bool:
        return self.verdict in ("full", "partial")


class JudgedAnswer(BaseModel):
    question_id: str
    question_type: QuestionType
    answer_hash: str
    judge: str
    outcome: Outcome | None = None  # None after an error
    gold_in_context: bool | None  # None when the question has no gold documents
    # Chunk level: every answer fact is in the chunks the answer saw (from context_recall).
    # None when no context recall run covers this answer.
    facts_in_context: bool | None = None
    correct: bool | None = None
    correct_reason: str = ""
    facts: list[JudgedFact] = []
    sentences: list[JudgedSentence] = []
    pairs: list[JudgedPair] = []
    errors: dict[str, str] = {}  # call name to what went wrong
    scores: dict[str, tuple[float, float]] = {}  # metric to (points, out of)

    def failed(self, metric: str) -> bool:
        return any(name.split()[0] in METRICS[metric] for name in self.errors)


def assemble(
    answer: Answer, question: Question, model: str, cache: Cache, official: bool = True,
    citations: bool = True, facts: bool = True, outcome: bool | None = None,
) -> JudgedAnswer:  # fmt: skip
    """Combine the cached verdicts of one answer into its scores."""
    gold = set(question.gold_doc_ids)
    result = JudgedAnswer(
        question_id=answer.question_id, question_type=question.question_type,
        answer_hash=answer_hash(answer), judge=model,
        gold_in_context=gold <= {c.doc_id for c in answer.context} if gold else None,
    )  # fmt: skip
    outputs: dict[str, Any] = {}
    for name, call in build_calls(
        answer, question, model, official, citations, facts, outcome
    ).items():
        try:
            outputs[name] = cache.verdict(call)
        except JudgeError as e:
            result.errors[name] = str(e)
    if answer.abstained:
        result.outcome = "marker"
    elif not answer_text(answer):
        result.outcome = "empty"
    elif "outcome" in outputs:
        result.outcome = outputs["outcome"].outcome
    if official:
        _add_official(result, answer, question, outputs, facts)
    if citations and not answer.abstained:
        _add_citations(result, answer, outputs)
    return result


def _add_official(
    result: JudgedAnswer,
    answer: Answer,
    question: Question,
    outputs: Mapping[str, Any],
    facts: bool = True,
) -> None:
    empty = not answer_text(answer)
    if empty:
        result.correct, result.correct_reason = False, "empty answer"
    elif found := outputs.get("correctness"):
        result.correct, result.correct_reason = found.aligned == "yes", found.reason
    if not result.failed("correctness"):
        result.scores["correctness"] = (float(bool(result.correct)), 1)
    if not facts:
        return
    for i, fact in enumerate(question.answer_facts, start=1):
        found = outputs.get(f"fact {i}")
        contained = found.contained == "yes" if found else (False if empty else None)
        reason = found.reason if found else ""
        result.facts.append(JudgedFact(fact=fact, contained=contained, reason=reason))

    if not result.failed("completeness"):
        share = 0.0 if empty else 1.0  # the benchmark's score when a question has no facts
        if result.facts:
            share = sum(bool(f.contained) for f in result.facts) / len(result.facts)
        result.scores["completeness"] = (share, 1)
        if not result.failed("combined"):
            result.scores["combined"] = (share if result.correct else 0.0, 1)


def _add_citations(result: JudgedAnswer, answer: Answer, outputs: Mapping[str, Any]) -> None:
    pairs = citation_pairs(answer)
    judged = _judged_pairs(pairs)
    chunks = _chunks_by_sentence(judged)
    faithful = outputs.get("faithfulness")
    cited = outputs.get("citations")
    sentence_items = {item.id: item for item in faithful.sentences} if faithful else {}
    pair_items = {item.id: item for item in cited.pairs} if cited else {}
    group_items = {item.id: item for item in cited.groups} if cited else {}

    for pair in pairs:
        item = pair_items.get(judged.get((pair.sentence, pair.chunk_id), ""))
        verdict, reason = (item.verdict, item.reason) if item else (None, "")
        sentence = sentence_items.get(pair.sentence)
        if pair.problem:
            verdict, reason = "invalid", pair.problem
        elif sentence is None:
            verdict = None  # unknown whether the sentence makes a claim
        elif sentence.verdict not in CLAIMS:
            verdict, reason = "no_claim", f"the sentence is {sentence.verdict}"
        result.pairs.append(
            JudgedPair(**pair.model_dump(exclude={"problem"}), verdict=verdict, reason=reason)
        )

    for i, sentence in enumerate(answer.sentences, start=1):
        id_ = f"S{i}"
        suffice, why = False, "no valid citation"
        if id_ in chunks:
            # A single citation already has its answer in the pair verdict.
            item = group_items.get(id_) or pair_items.get(judged[id_, chunks[id_][0]])
            suffice, why = (item.verdict == "full", item.reason) if item else (None, "")
        found = sentence_items.get(id_)
        result.sentences.append(
            JudgedSentence(
                id=id_, text=sentence.text, verdict=found.verdict if found else None,
                reason=found.reason if found else "", citations_suffice=suffice,
                citations_reason=why,
            )
        )  # fmt: skip

    claims = [s for s in result.sentences if s.verdict in CLAIMS]
    checked = [s for s in result.sentences if s.verdict in (*CLAIMS, *ABSENCES)]
    counted = [p for p in result.pairs if p.verdict != "no_claim"]
    if not result.failed("faithfulness"):
        right = sum(s.verdict in ("supported", "absence_true") for s in checked)
        result.scores["faithfulness"] = (right, len(checked))
    if not result.failed("citation_precision"):
        result.scores["citation_precision"] = (sum(p.good for p in counted), len(counted))
    if not result.failed("citation_recall"):
        hits = sum(bool(s.citations_suffice) for s in claims)
        result.scores["citation_recall"] = (hits, len(claims))


# --- Report ---


class MetricRow(BaseModel):
    estimate: Estimate | None  # None when there was nothing to score
    answers: int
    out_of: float  # questions, claims or citations in the denominator
    errors: int  # answers left out because a call failed


class Refusals(BaseModel):
    """How one group of questions was answered, and how often the official metric accepted it."""

    n: int
    outcomes: dict[str, int]  # an outcome to its count; "unknown" after an error
    incorrect: int  # judged incorrect by the official metric, whatever the outcome
    refused: int  # by marker or in prose
    refused_with_gold: int  # refused although every gold document was in the context
    refused_with_facts: int | None = None  # refused although the chunks shown held every fact


class Report(BaseModel):
    n: int
    failed_calls: dict[str, int]  # error message to count
    answerable: Refusals
    unanswerable: Refusals
    overall: dict[str, MetricRow]
    by_type: dict[str, dict[str, MetricRow]]


def ratio_estimate(
    rows: Sequence[tuple[float, float]], resamples: int = 2_000, seed: int = 0
) -> Estimate | None:
    """Sum of points over sum of denominators, with a bootstrap interval over questions."""
    total = math.fsum(d for _, d in rows)
    if not total:
        return None
    rng = random.Random(seed)
    ratios = []
    for _ in range(resamples):
        picks = rng.choices(rows, k=len(rows))
        if out_of := math.fsum(d for _, d in picks):
            ratios.append(math.fsum(p for p, _ in picks) / out_of)
    return Estimate(
        mean=math.fsum(p for p, _ in rows) / total,
        low=percentile(ratios, 2.5),
        high=percentile(ratios, 97.5),
    )


def _metric_rows(judged: Sequence[JudgedAnswer]) -> dict[str, MetricRow]:
    table = {}
    for metric in METRICS:
        scores = [j.scores[metric] for j in judged if metric in j.scores]
        errors = sum(j.failed(metric) for j in judged)
        if scores or errors:
            table[metric] = MetricRow(
                estimate=ratio_estimate(scores), answers=len(scores),
                out_of=sum(d for _, d in scores), errors=errors,
            )  # fmt: skip
    return table


def _refusals(judged: Sequence[JudgedAnswer]) -> Refusals:
    refused = [j for j in judged if j.outcome in ("marker", "declined")]
    return Refusals(
        n=len(judged),
        outcomes=dict(Counter(j.outcome or "unknown" for j in judged)),
        incorrect=sum(j.correct is False for j in judged),
        refused=len(refused),
        refused_with_gold=sum(j.gold_in_context is True for j in refused),
        refused_with_facts=(
            sum(j.facts_in_context is True for j in refused)
            if any(j.facts_in_context is not None for j in judged) else None
        ),
    )  # fmt: skip


def summarise(judged: Sequence[JudgedAnswer]) -> Report:
    by_type: dict[str, list[JudgedAnswer]] = {}
    for j in judged:
        by_type.setdefault(j.question_type, []).append(j)
    return Report(
        n=len(judged),
        failed_calls=dict(Counter(e for j in judged for e in j.errors.values()).most_common()),
        answerable=_refusals([j for j in judged if j.question_type != UNANSWERABLE]),
        unanswerable=_refusals([j for j in judged if j.question_type == UNANSWERABLE]),
        overall=_metric_rows(judged),
        by_type={name: _metric_rows(by_type[name]) for name in sorted(by_type)},
    )


def format_report(report: Report) -> str:
    lines = [
        "| metric | value | 95% interval | answers | out of | errors |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in report.overall.items():
        e = row.estimate
        value = f"{e.mean:.3f} | {e.low:.3f} to {e.high:.3f}" if e else "n/a | n/a"
        lines.append(f"| {name} | {value} | {row.answers} | {row.out_of:g} | {row.errors} |")
    names = list(report.overall)
    lines += ["", f"| question type | {' | '.join(names)} |", "| --- " * (len(names) + 1) + "|"]
    for question_type, table in report.by_type.items():
        cells = []
        for name in names:
            row = table.get(name)
            value = f"{row.estimate.mean:.3f}" if row and row.estimate else "n/a"
            cells.append(f"{value} ({row.answers if row else 0})")
        lines.append(f"| {question_type} | {' | '.join(cells)} |")
    if any(o in g.outcomes for g in (report.answerable, report.unanswerable) for o in JUDGED):
        outcomes = (*get_args(Outcome), "unknown")
        lines += ["", f"| questions | n | {' | '.join(outcomes)} |", "| --- " * 8 + "|"]
        for name, group in (
            ("answerable", report.answerable),
            ("unanswerable", report.unanswerable),
        ):
            counts = " | ".join(str(group.outcomes.get(o, 0)) for o in outcomes)
            lines.append(f"| {name} | {group.n} | {counts} |")
        a, u = report.answerable, report.unanswerable
        chunk_level = (
            f"{a.refused_with_facts} with every answer fact in the chunks shown (chunk level)"
            if a.refused_with_facts is not None
            else "chunk level unknown: run context_recall on this answer file"
        )
        lines += [
            "",
            f"Refusals: {a.refused} of {a.n} answerable questions. {chunk_level}; "
            f"{a.refused_with_gold} with every gold document in the context (document level, "
            "which counts a refusal as false even when the answer's chunk was not shown).",
            f"Wrong answers to unanswerable questions: {u.incorrect} of {u.n}.",
        ]
    lines += [
        "",
        f"Failed or missing calls: {sum(report.failed_calls.values())}",
        *(f"- {count} x {message}" for message, count in report.failed_calls.items()),
    ]
    return "\n".join(lines)


def failure_examples(
    judged: Sequence[JudgedAnswer], questions: Mapping[str, Question], n: int = 5
) -> str:
    """Examples taken in turn from each kind of failure, never the same answer twice."""
    kinds: dict[str, list[tuple[JudgedAnswer, str]]] = {}
    for j in sorted(judged, key=lambda j: j.question_id):
        if j.outcome in ("marker", "declined") and j.question_type != UNANSWERABLE:
            false = j.facts_in_context if j.facts_in_context is not None else j.gold_in_context
            kind = "false refusal" if false else "refusal, evidence not shown"
            if j.facts_in_context is not None:
                found = "were" if j.facts_in_context else "were not"
                detail = f"{j.outcome}, and the answer facts {found} all in the chunks shown"
            else:
                found = "was" if j.gold_in_context else "was not"
                detail = f"{j.outcome}, and every gold document {found} in the context"
            kinds.setdefault(kind, []).append((j, detail))
        elif j.correct is False:
            kinds.setdefault("incorrect", []).append((j, j.correct_reason))
        if bad := [s for s in j.sentences if s.verdict in ("unsupported", "absence_false")]:
            detail = f'{bad[0].id} "{bad[0].text}": {bad[0].reason}'
            kinds.setdefault("unsupported claim", []).append((j, detail))
        if wrong := [p for p in j.pairs if p.verdict not in (None, "no_claim") and not p.good]:
            detail = f"{wrong[0].id} is {wrong[0].verdict}: {wrong[0].reason}"
            kinds.setdefault("bad citation", []).append((j, detail))
    lines: list[str] = []
    seen: set[str] = set()
    while len(lines) < n and any(kinds.values()):
        for kind, examples in kinds.items():
            while examples and examples[0][0].question_id in seen:
                examples.pop(0)
            if examples and len(lines) < n:
                j, detail = examples.pop(0)
                seen.add(j.question_id)
                question = " ".join(questions[j.question_id].question.split())
                lines.append(
                    f"- **{j.question_id}** ({j.question_type}), {kind}: {question}\n  - {detail}"
                )
    return "\n".join(lines)


# --- Human labels ---

LABEL_HELP = """\
# Answer labels

Fill in the lines that end with a colon, then save. Use y, n, or ? if you cannot decide.
- `correct:` y if the answer gives the key information in the gold answer and nothing in it
  conflicts with the gold answer. Extra detail is fine.
- `S1-C1:` (sentence 1, citation 1) y if that document, by itself, supports at least part of the
  sentence and nothing in it contradicts the sentence. Use ? if the sentence only says that
  something is missing from the documents, or makes no claim.
"""
_ANSWER_LINE = re.compile(r"## \d+ of \d+ \| (\S+) \| (\w+)")
_LABEL_LINE = re.compile(r"(correct|S\d+-C\d+):(.*)")

Labels = dict[tuple[str, str], bool | None]  # (question id, label name); None if not decided


def pick_for_labelling(
    answers: Sequence[Answer], questions: Mapping[str, Question], n: int, seed: int
) -> list[Answer]:
    """Half likely failures, chosen without a judge, and half other answers, in random order."""
    if n > len(answers):
        raise ValueError(f"need {n} answers to label, only {len(answers)} available")

    def risky(answer: Answer) -> bool:
        gold = set(questions[answer.question_id].gold_doc_ids)
        return answer.abstained or not gold or not gold <= {c.doc_id for c in answer.context}

    rng = random.Random(seed)
    shuffled = rng.sample(list(answers), len(answers))
    likely = [a for a in shuffled if risky(a)]
    others = [a for a in shuffled if not risky(a)]
    n_likely = max(min(n // 2, len(likely)), n - len(others))
    picked = likely[:n_likely] + others[: n - n_likely]
    rng.shuffle(picked)
    return picked


def _quoted(text: str) -> str:
    """Markdown quote. No line of it can look like a label."""
    return "\n".join(f"> {line}" for line in text.splitlines())


def format_labels(
    answers: Sequence[Answer], questions: Mapping[str, Question], max_citations: int, seed: int
) -> str:
    """The file to fill in, with a random few citations per answer to keep it short."""
    rng = random.Random(seed)
    parts = [LABEL_HELP]
    for i, answer in enumerate(answers, start=1):
        question = questions[answer.question_id]
        parts.append(f"## {i} of {len(answers)} | {answer.question_id} | {answer_hash(answer)}")
        parts.append(f"**Question**\n{_quoted(question.question)}")
        parts.append(f"**Gold answer**\n{_quoted(question.gold_answer)}")
        parts.append(f"**Our answer**\n{_quoted(answer_text(answer) or '(empty)')}")
        parts.append("correct:")
        if answer.abstained:
            continue
        valid = [p for p in citation_pairs(answer) if not p.problem]
        sample = {p.id for p in rng.sample(valid, min(max_citations, len(valid)))}
        pairs = [p for p in valid if p.id in sample]
        chunks = {c.chunk_id: c for c in answer.context}
        for chunk_id in dict.fromkeys(p.chunk_id for p in pairs):  # each document appears once
            chunk = chunks[chunk_id]
            title = " ".join(chunk.title.split())
            parts.append(f"### Cited document: {title}\n{_quoted(chunk.text)}")
            for pair in pairs:
                if pair.chunk_id == chunk_id:
                    text = answer.sentences[int(pair.sentence[1:]) - 1].text
                    parts.append(f"{_quoted(f'**{pair.sentence}** {text}')}\n\n{pair.id}:")
    return "\n\n".join(parts) + "\n"


def parse_labels(text: str) -> tuple[dict[str, str], Labels]:
    """Return the answer hash of each question, and every label."""
    hashes: dict[str, str] = {}
    labels: Labels = {}
    question_id = ""
    for number, line in enumerate(text.splitlines(), start=1):
        if heading := _ANSWER_LINE.fullmatch(line.strip()):
            question_id = heading[1]
            hashes[question_id] = heading[2]
        elif question_id and (match := _LABEL_LINE.fullmatch(line.strip())):
            value = match[2].strip().lower()
            if value not in ("y", "yes", "n", "no", "?", ""):
                raise ValueError(f"line {number}: {value!r} is not y, n or ?")
            labels[question_id, match[1]] = None if value in ("?", "") else value[0] == "y"
    return hashes, labels


class Agreement(BaseModel):
    """Judge against human. A false accept is a judge yes where the human said no."""

    both_yes: int
    false_accepts: int
    false_rejects: int
    both_no: int

    @property
    def n(self) -> int:
        return self.both_yes + self.false_accepts + self.false_rejects + self.both_no

    @property
    def raw(self) -> float:
        return (self.both_yes + self.both_no) / self.n

    @property
    def wilson(self) -> tuple[float, float]:
        z, n, p = 1.959964, self.n, self.raw
        centre = p + z * z / (2 * n)
        spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa. None when both raters used one and the same label throughout."""
        judge_yes = self.both_yes + self.false_accepts
        human_yes = self.both_yes + self.false_rejects
        n = self.n
        chance = (judge_yes * human_yes + (n - judge_yes) * (n - human_yes)) / n**2
        return None if chance == 1 else (self.raw - chance) / (1 - chance)

    @property
    def ac1(self) -> float:
        """Gwet's AC1, which stays stable when nearly all labels are the same."""
        yes = (2 * self.both_yes + self.false_accepts + self.false_rejects) / (2 * self.n)
        chance = 2 * yes * (1 - yes)
        return (self.raw - chance) / (1 - chance)


class Comparison(BaseModel):
    tables: dict[str, Agreement]
    unlabelled: int
    judge_errors: int
    no_claim: int  # labelled citations on sentences where the judge saw no claim
    disagreements: list[str]


def compare_labels(text: str, judged: Mapping[str, JudgedAnswer]) -> Comparison:
    hashes, labels = parse_labels(text)
    for question_id, hash_ in hashes.items():
        if question_id not in judged:
            raise ValueError(f"question {question_id} is labelled but has no judgement")
        if judged[question_id].answer_hash != hash_:
            raise ValueError(f"question {question_id}: the labels belong to another answer")
    counts: dict[str, Counter[tuple[bool, bool]]] = {}
    unlabelled = judge_errors = no_claim = 0
    disagreements = []
    for (question_id, name), human in labels.items():
        j = judged[question_id]
        if name == "correct":
            group, verdict, reason = "answer correctness", j.correct, j.correct_reason
        else:
            pair = next((p for p in j.pairs if p.id == name), None)
            if pair is None:
                raise ValueError(f"{question_id} {name} is labelled but was not judged")
            if human is not None and pair.verdict == "no_claim":
                no_claim += 1
                continue
            group, reason = "citation support", pair.reason
            verdict = pair.good if pair.verdict else None
        if human is None:
            unlabelled += 1
        elif verdict is None:
            judge_errors += 1
        else:
            counts.setdefault(group, Counter())[verdict, human] += 1
            if verdict != human:
                kind = "false accept" if verdict else "false reject"
                disagreements.append(f"{question_id} {name}, {kind}: {reason}")
    tables = {
        group: Agreement(
            both_yes=c[True, True], false_accepts=c[True, False],
            false_rejects=c[False, True], both_no=c[False, False],
        )
        for group, c in counts.items()
    }  # fmt: skip
    return Comparison(
        tables=tables, unlabelled=unlabelled, judge_errors=judge_errors, no_claim=no_claim,
        disagreements=disagreements,
    )  # fmt: skip


def format_comparison(comparison: Comparison) -> str:
    parts = []
    for group, a in comparison.tables.items():
        low, high = a.wilson
        kappa = "undefined" if a.kappa is None else f"{a.kappa:.2f}"
        parts.append(
            f"### {group}, {a.n} labels\n\n"
            "| | human yes | human no |\n| --- | --- | --- |\n"
            f"| judge yes | {a.both_yes} | {a.false_accepts} |\n"
            f"| judge no | {a.false_rejects} | {a.both_no} |\n\n"
            f"Raw agreement {a.raw:.2f} (95% interval {low:.2f} to {high:.2f}), "
            f"Cohen's kappa {kappa}, Gwet's AC1 {a.ac1:.2f}, "
            f"{a.false_accepts} false accepts, {a.false_rejects} false rejects."
        )
    parts.append(
        f"Left out: {comparison.unlabelled} without a label, {comparison.judge_errors} with a "
        f"judge error, {comparison.no_claim} on sentences the judge says make no claim."
    )
    if comparison.disagreements:
        parts.append("\n".join(f"- {line}" for line in comparison.disagreements))
    return "\n\n".join(parts)


# --- Command line ---


def load_lines[M: (Answer, JudgedAnswer)](path: Path, schema: type[M]) -> dict[str, M]:
    """Read one model per line, keyed by question id."""
    rows: dict[str, M] = {}
    # Document text can hold characters that splitlines() would also treat as line ends.
    for line in path.read_text().split("\n"):
        if line.strip():
            row = schema.model_validate_json(line)
            if row.question_id in rows:
                raise ValueError(f"{path.name}: question {row.question_id} appears twice")
            rows[row.question_id] = row
    return rows


def load_answers(path: Path, split: str, limit: int | None = None) -> list[Answer]:
    """Answers of one split in file order, so a larger limit extends a smaller one."""
    ids = set(load_split()[split])
    answers = [a for a in load_lines(path, Answer).values() if a.question_id in ids][:limit]
    if not answers:
        raise ValueError(f"{path.name} has no answers to {split} questions")
    return answers


@contextmanager
def single_process(directory: Path) -> Iterator[None]:
    """Stop two judge processes from paying for the same calls."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another judge process is running") from None
        yield


def connect() -> openai.OpenAI:
    load_dotenv(ROOT / ".env")
    try:
        # No automatic retries: a request that timed out may have been billed already.
        return openai.OpenAI(timeout=300, max_retries=0)
    except openai.OpenAIError:
        raise ValueError("OPENAI_API_KEY is not set in .env") from None


def format_dry_run(calls: Sequence[Call], todo: Sequence[Call], ledger: Ledger) -> str:
    prices = load_config().prices
    lines = [
        "| call | calls | est. input tokens | est. output tokens |",
        "| --- | --- | --- | --- |",
    ]
    for kind in OUTPUTS:
        tokens = [c.estimated_tokens() for c in todo if c.kind == kind]
        if tokens:
            lines.append(
                f"| {kind} | {len(tokens)} | {sum(i for i, _ in tokens):,} "
                f"| {sum(o for _, o in tokens):,} |"
            )
    lines += ["", f"{len(calls) - len(todo)} of {len(calls)} calls are already cached or pending."]
    for batch, name in ((False, "live"), (True, "batch")):
        expected = sum(call_usd(prices[c.model], *c.estimated_tokens(), batch) for c in todo)
        worst = worst_usd(todo, batch)
        lines.append(f"{name}: ${expected:.4f} expected, ${worst:.4f} worst case")
    spent, cap = ledger.spent(PROVIDER), ledger.caps_usd[PROVIDER]
    lines.append(f"{PROVIDER} spend so far: ${spent:.2f} of ${cap:.2f}. No API call was made.")
    return "\n".join(lines)


def unpaid(calls: Iterable[Call], cache: Cache, pending: Iterable[Batch]) -> list[Call]:
    """Calls without a usable verdict that are not already waiting in a batch."""
    submitted = {call.key for batch in pending for call in batch.calls}
    return [c for c in calls if cache.needs(c) and c.key not in submitted]


def make_calls(
    calls: Sequence[Call], cache: Cache, ledger: Ledger, *, batch: bool, run: str
) -> None:
    """Pay for the missing verdicts, live or as a batch."""
    batches = Batches(None, cache, ledger)
    if unpaid(calls, cache, batches.pending()) or batches.pending():
        batches.client = connect()
        batches.recover()
    pending = batches.pending()
    todo = unpaid(calls, cache, pending)
    retries = sum(cache.get(c) is not None for c in todo)
    print(f"{len(todo)} calls to make, {retries} of them retries of earlier errors")
    if not todo:
        return
    if batch:
        sent = batches.submit(todo)
        print(f"submitted {sent.batch_id}, worst case ${sent.worst_usd:.2f}")
        return
    reserved = sum(b.worst_usd for b in pending)
    run_live(todo, batches.client, cache, ledger, run=run, reserved_usd=reserved)


def judge_answers(args: argparse.Namespace, cache: Cache, ledger: Ledger) -> None:
    """The run, submit and report commands."""
    questions = {q.question_id: q for q in load_questions()}
    answers = load_answers(args.answers, args.split, args.limit)
    wanted = {
        "official": args.metrics != "citations",
        "citations": args.metrics in ("all", "citations"),
        "facts": args.metrics in ("all", "official"),
        "outcome": args.metrics in ("all", "citations", "refusals"),
    }
    calls: dict[str, Call] = {}
    for answer in answers:
        built = build_calls(answer, questions[answer.question_id], args.model, **wanted)
        calls |= {call.key: call for call in built.values()}

    if args.command != "report" and args.dry_run:
        todo = unpaid(calls.values(), cache, Batches(None, cache, ledger).pending())
        print(format_dry_run(list(calls.values()), todo, ledger))
        return
    if args.command != "report":
        with single_process(cache.directory):
            make_calls(
                list(calls.values()), cache, ledger,
                batch=args.command == "submit", run=f"judge {args.answers.stem}",
            )  # fmt: skip
    if args.command == "submit":
        print("run `collect` later, then `report`")
        return

    judged = [assemble(a, questions[a.question_id], args.model, cache, **wanted) for a in answers]
    add_facts_in_context(judged, context_recall_path(cache.directory, args.answers.stem,
                                                     args.split, args.model))  # fmt: skip
    path = cache.directory / f"{args.answers.stem}-{args.split}-{args.model}.jsonl"
    _write(path, "".join(j.model_dump_json() + "\n" for j in judged))
    print(f"### {args.answers.stem}, {args.split} split, judged by {args.model}\n")
    print(format_report(summarise(judged)))
    if args.split == "dev":
        print(f"\n#### Failure examples\n\n{failure_examples(judged, questions) or 'none'}")
    print(f"\nwrote {path}")


def context_recall_path(directory: Path, stem: str, split: str, model: str) -> Path:
    """Where context_recall writes its results for all chunks of an answer file."""
    return directory / f"context-{stem}-{split}-kall-{model}.jsonl"


def add_facts_in_context(judged: Sequence[JudgedAnswer], path: Path) -> None:
    """Fill facts_in_context from a context recall run, if one exists. Results that failed or
    have no information facts leave it None."""
    if not path.exists():
        return
    found = {}
    for line in path.read_text().split("\n"):
        if line.strip():
            row = json.loads(line)
            if not row.get("error") and row.get("facts"):
                found[row["question_id"]] = all(f["found"] for f in row["facts"])
    for j in judged:
        j.facts_in_context = found.get(j.question_id)


def export_labels(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise ValueError(f"{args.out} exists, and may hold labels")
    questions = {q.question_id: q for q in load_questions()}
    answers = pick_for_labelling(load_answers(args.answers, "dev"), questions, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(format_labels(answers, questions, args.max_citations, args.seed))
    print(f"wrote {len(answers)} answers to {args.out}")


def main(argv: Sequence[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(prog="judge", description="Score generated answers")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("run", "judge now, at full price"),
        ("submit", "judge through the Batch API, at half price"),
        ("report", "score the verdicts already collected"),
    ):
        command = commands.add_parser(name, help=help_)
        command.add_argument("answers", type=Path, help="JSONL file of answers")
        command.add_argument("--model", choices=config.judging.candidates, required=True)
        command.add_argument("--split", choices=["dev", "test"], default="dev")
        command.add_argument(
            "--metrics",
            choices=["all", "official", "citations", "correctness", "refusals"],
            default="all",
        )
        command.add_argument("--limit", type=int, help="judge only the first N answers")
        if name != "report":
            command.add_argument("--dry-run", action="store_true", help="show the cost and stop")
    commands.add_parser("collect", help="fetch finished batches")
    export = commands.add_parser("export-labels", help="write dev answers for hand labelling")
    export.add_argument("answers", type=Path, help="JSONL file of answers")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--n", type=int, default=30)
    export.add_argument("--max-citations", type=int, default=3, help="to label per answer")
    export.add_argument("--seed", type=int, default=config.split.seed)
    agree = commands.add_parser("agree", help="compare the judge with hand labels")
    agree.add_argument("labels", type=Path)
    agree.add_argument("judgements", type=Path, help="JSONL written by run or report")
    args = parser.parse_args(argv)

    cache = Cache(config.paths.cache / "judgements")
    ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
    try:
        if args.command == "collect":
            with single_process(cache.directory):
                for line in Batches(connect(), cache, ledger).collect():
                    print(line)
        elif args.command == "export-labels":
            export_labels(args)
        elif args.command == "agree":
            judged = load_lines(args.judgements, JudgedAnswer)
            print(format_comparison(compare_labels(args.labels.read_text(), judged)))
        else:
            judge_answers(args, cache, ledger)
    except openai.OpenAIError as error:  # its message can contain part of the API key
        sys.exit(f"error: {type(error).__name__} {getattr(error, 'status_code', '')}")
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
