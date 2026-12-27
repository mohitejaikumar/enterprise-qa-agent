"""Answer each question from retrieved context, citing block numbers.

Phase 0 shows the top k whole documents of a retrieval run. With --chunks, the run is a chunk
ranking (question_id, chunk_ids) instead, and the model reads its best chunks up to --budget
tokens (Phase 3). Only the prompt asks for citations and honesty; nothing checks the reply here.

    uv run python -m enterprise_qa.answering RUN.jsonl [--split dev|test]
        [--chunks STRATEGY --budget TOKENS] [--limit N | --ids FILE] [--workers 4] [--dry-run]
        [--hide-evidence]

--hide-evidence asks only the hidden-evidence questions (D12), with the chunks of their gold
documents taken out of the ranking, so the context is what search would find if those
documents did not exist. The right reply is then "I don't know".

Answers go to data/cache/answers/, with unresolved failures beside them in *.failures.jsonl.
A rerun skips answered questions and retries failed ones.
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel
from tqdm import tqdm

from enterprise_qa import retries
from enterprise_qa.bm25 import read_subset
from enterprise_qa.chunk_eval import fill_budget
from enterprise_qa.chunking import STRATEGIES, Chunk, load_chunks
from enterprise_qa.config import ROOT, Answering, Price, load_config
from enterprise_qa.data import iter_documents, load_questions
from enterprise_qa.eval_sets import load_hidden_evidence, load_split
from enterprise_qa.retrieval_metrics import load_run, percentile
from enterprise_qa.schemas import Answer, Citation, ContextChunk, Question, Retrieval, Sentence
from enterprise_qa.spend import Ledger, SpendCapExceeded

NO_ANSWER = "ANSWER_NOT_IN_CONTEXT"  # this string occurs in no document of the corpus
UNKNOWN_BLOCK = "unknown-block:"  # chunk id prefix for a cited number that was never shown

SYSTEM_PROMPT = f"""\
You answer questions about a company, using only the numbered context blocks in the message.

- Use only facts stated in the blocks. Do not use outside knowledge and do not guess.
- End every sentence with the number of each block that supports it, like [1] or [2][4].
- Write plain sentences or bullet points, without headings or tables.
- If the blocks answer only part of the question, answer that part and say what is missing.
- If the blocks do not contain the answer, reply with exactly {NO_ANSWER} and nothing else.
"""

MATCH_RULES = """\
- First check that the blocks are about the exact thing the question names: the same company,
  customer, person, incident, ticket, product, version or date. A block about a similar but
  different one does not answer the question.
- If the blocks hold only such near matches, say in one sentence that they do not cover what was
  asked. You may then name the closest match, saying plainly that it is a different one.
"""


def build_match_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """The Phase 0 prompt plus a check that the blocks are about what was asked (E23)."""
    request = build_request(question, chunks, settings)
    request["system"] = SYSTEM_PROMPT + MATCH_RULES
    return request


STRICT_MATCH_RULES = f"""\
- First check that the blocks are about the exact thing the question names: the same company,
  customer, person, incident, ticket, product, version or date. A block about a similar but
  different one does not answer the question.
- If the blocks hold only such near matches, the answer is not in the blocks: reply with exactly
  {NO_ANSWER} and nothing else. Do not describe the near matches.
"""


def build_strict_match_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """The near-match check without leave to name the closest match (E24)."""
    request = build_request(question, chunks, settings)
    request["system"] = SYSTEM_PROMPT + STRICT_MATCH_RULES
    return request


COMMIT_RULES = """\
- If a block states the answer plainly, state it plainly. Do not call it unconfirmed, unclear,
  undecided or "not a single standard" only because other blocks discuss drafts, proposals or
  alternatives.
- If blocks disagree, give one answer: the one a block records as the final decision, the
  approved, adopted or current version, or else the newest. Mention the other in at most one
  clause and say why it does not apply, for example that it was proposed, older or superseded.
- Say that the answer is not settled only if the blocks themselves say it is still open.
"""


def build_commit_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """The plain prompt plus a rule to commit to the answer a block states (E46)."""
    request = build_request(question, chunks, settings)
    request["system"] = SYSTEM_PROMPT + COMMIT_RULES
    return request


MAX_PROMPT_TOKENS = 100_000  # the configured price holds only up to here
OVERHEAD_TOKENS = 1_000  # allowance for tokens the API adds around our text
CHARS_PER_TOKEN = 2.5  # Anthropic's rough figure for this tokenizer, used for estimates only
RETRY_WAITS_S = (2, 10, 30)
TIMEOUT_S = 120


class Failure(BaseModel):
    """A question without a usable reply. It is neither an answer nor an abstention."""

    question_id: str
    reason: str
    detail: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


# --- Prompt ---


def build_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """Arguments for the API call. Takes the question text alone, so no label can leak in."""
    blocks = "\n\n".join(
        f'<block number="{n}">\nTitle: {c.title}\n\n{c.text}\n</block>'
        for n, c in enumerate(chunks, start=1)
    )
    return {
        "model": settings.model,
        "max_tokens": settings.max_output_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": settings.effort},
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": f"{blocks}\n\nQuestion: {question}"}],
    }


def prompt_text(request: Mapping[str, Any]) -> str:
    return request["system"] + request["messages"][0]["content"]


def max_input_tokens(request: Mapping[str, Any]) -> int:
    """Upper bound on prompt tokens: a token covers at least one byte of text."""
    return len(prompt_text(request).encode()) + OVERHEAD_TOKENS


def worst_case_usd(request: Mapping[str, Any], price: Price) -> float:
    return price.usd(max_input_tokens(request), request["max_tokens"])


# --- Reply parsing ---

_ONE_MARKER = r"\[\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*\]"  # [1], [1, 2] or [1-3]
_MARKERS = rf"{_ONE_MARKER}(?:\s*,?\s*{_ONE_MARKER})*"
MARKERS = re.compile(rf"\s*(?P<numbers>{_MARKERS})")
SENTENCE_END = re.compile(
    rf"(?P<before>{_MARKERS})?[.!?]+[\"'”’)*_]*(?P<after>\s*{_MARKERS})?(?=\s+(?P<next>\S))"
)
# Full stops that do not end a sentence: abbreviations, initials and list numbers.
ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|vs|cf|approx|Mr|Mrs|Ms|Dr|Prof|St|[A-Z])|^\W*\d{1,2})\.\W*$"
)
NUMBER_ABBREVIATION = re.compile(
    r"\b(?:No|Fig|Sec|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.$"
)
BULLET = re.compile(r"^\s*[-*•]\s+")
CODE_SPAN = re.compile(r"`[^`]*`")


def split_sentences(line: str) -> list[str]:
    """Split one line into sentences, each keeping the citation markers around its full stop."""
    if line.lstrip().startswith("|"):  # a table row stays whole
        return [line]
    masked = _mask_code(line)
    pieces, start = [], 0
    for end in SENTENCE_END.finditer(masked):
        if not (end["before"] or end["after"]):
            head = masked[start : end.end()]
            if (
                end["next"].islower()
                or ABBREVIATION.search(head)
                or (end["next"].isdigit() and NUMBER_ABBREVIATION.search(head))
            ):
                continue
        pieces.append(line[start : end.end()])
        start = end.end()
    return [*pieces, line[start:]]


def parse_sentence(text: str, chunks: Sequence[ContextChunk]) -> Sentence:
    """Take the citation markers out of the text and map their numbers to chunk ids."""
    kept, start = "", 0
    numbers: list[int] = []
    for marker in MARKERS.finditer(_mask_code(text)):
        kept += text[start : marker.start()]
        start = marker.end()
        numbers += _cited_numbers(marker["numbers"])
    citations = [
        Citation(
            chunk_id=chunks[n - 1].chunk_id if 1 <= n <= len(chunks) else f"{UNKNOWN_BLOCK}{n}"
        )
        for n in dict.fromkeys(numbers)
    ]
    return Sentence(text=(kept + text[start:]).strip(), citations=citations)


def parse_reply(reply: str, chunks: Sequence[ContextChunk]) -> tuple[list[Sentence], bool]:
    """Return the cited sentences and whether the model abstained.

    Every line starts a new sentence, and a fenced code block is kept as one. Markers inside
    code are code. A line holding only markers belongs to the sentence before it.
    """
    abstained = NO_ANSWER in reply
    sentences: list[Sentence] = []
    code: list[str] | None = None
    for line in reply.replace(NO_ANSWER, "").splitlines():
        is_fence = line.lstrip().startswith("```") and line.count("```") == 1
        if code is not None or is_fence:
            code = [*(code or []), line]
            if is_fence and len(code) > 1:
                sentences.append(Sentence(text="\n".join(code)))
                code = None
            continue
        for piece in split_sentences(BULLET.sub("", line)):
            sentence = parse_sentence(piece, chunks)
            if any(c.isalnum() for c in sentence.text) or (sentence.citations and not sentences):
                sentences.append(sentence)
            elif sentence.citations:
                cited = [*sentences[-1].citations, *sentence.citations]
                sentences[-1].citations = list({c.chunk_id: c for c in cited}.values())
    if code:
        sentences.append(Sentence(text="\n".join(code)))
    return sentences, abstained


def _mask_code(text: str) -> str:
    """Hide inline code behind same-length filler, so positions still match the original."""
    return CODE_SPAN.sub(lambda m: "X" * len(m[0]), text)


# --- Quoted citations (Gate F, option B) ---

QUOTES_PROMPT = f"""\
You answer questions about a company, using only the numbered context blocks in the message.

- Use only facts stated in the blocks. Do not use outside knowledge and do not guess.
- Reply in the given JSON format. Put the answer's sentences in `sentences`, in order, as plain
  sentences without headings, tables or citation markers.
- For each sentence, list every block it rests on. For each block, copy into `quote` the shortest
  passage of that block that supports the sentence, word for word, exactly as written in the
  block: no ellipses, no changed words, no passages joined together. Use one citation per passage.
- Every sentence that states a fact needs at least one citation.
- If the blocks answer only part of the question, answer that part and say what is missing.
- If the blocks do not contain the answer, set `status` to "{NO_ANSWER}" and leave `sentences`
  empty.
"""

QUOTES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", NO_ANSWER]},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "block": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": ["block", "quote"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "sentences"],
    "additionalProperties": False,
}


def build_quotes_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """The Phase 0 request in the JSON format: same blocks, same rules, quoted citations."""
    request = build_request(question, chunks, settings)
    request["system"] = QUOTES_PROMPT
    request["output_config"] = {
        "effort": settings.effort,
        "format": {"type": "json_schema", "schema": QUOTES_SCHEMA},
    }
    return request


def parse_quotes_reply(reply: str, chunks: Sequence[ContextChunk]) -> tuple[list[Sentence], bool]:
    """Sentences with their quoted citations. Raises ValueError on a reply that is not JSON."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {e}") from e
    sentences = []
    for item in data["sentences"]:
        text = MARKERS.sub("", item["text"]).strip()
        citations = [
            Citation(
                chunk_id=(
                    chunks[c["block"] - 1].chunk_id
                    if 1 <= c["block"] <= len(chunks)
                    else f"{UNKNOWN_BLOCK}{c['block']}"
                ),
                quote=c["quote"],
            )
            for c in item["citations"]
        ]
        if text:
            sentences.append(Sentence(text=text, citations=citations))
    return sentences, data["status"] == NO_ANSWER


QUOTES_FULL_RULES = """\
- Quoting must not make the answer shorter. Be as complete as you would be without quotes: give
  every detail the question asks for (each item, step, number, date, name and owner), from every
  block that holds part of the answer.
- A sentence that combines facts from several blocks cites each of them, one quote per block.
"""
QUOTES_FULL_MAX_TOKENS = 8_000  # quoted JSON is long; 13 of 300 B answers passed 3,000 tokens


def build_quotes_full_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """B2: option B plus a completeness rule and room for longer replies (E19)."""
    request = build_quotes_request(question, chunks, settings)
    request["system"] = QUOTES_PROMPT + QUOTES_FULL_RULES
    request["max_tokens"] = QUOTES_FULL_MAX_TOKENS
    return request


QUOTES_INFER_RULES = """\
- A sentence may state a conclusion that no single passage says in so many words, when it follows
  directly from the quoted passages taken together (for example, a cause and its effect stated in
  different places). Quote every passage the conclusion rests on. Do not hedge a conclusion the
  passages support, and do not draw one that needs facts the blocks do not give.
"""


def build_quotes_infer_request(
    question: str, chunks: Sequence[ContextChunk], settings: Answering
) -> dict[str, Any]:
    """B3: B2 plus leave to state conclusions that follow from several quotes (E20)."""
    request = build_quotes_full_request(question, chunks, settings)
    request["system"] += QUOTES_INFER_RULES
    return request


@dataclass(frozen=True)
class Style:
    """How the model is asked to cite, and how its reply is read."""

    name: str
    build: Callable[[str, Sequence[ContextChunk], Answering], dict[str, Any]]
    parse: Callable[[str, Sequence[ContextChunk]], tuple[list[Sentence], bool]]


def _cited_numbers(markers: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"[,;\]]", markers):
        if ends := [int(n) for n in re.findall(r"\d+", part)]:
            numbers += range(min(ends), max(ends) + 1)
    return numbers


# --- Model calls ---


class Budget:
    """Checks the spend cap against recorded spend plus the worst case of calls in flight."""

    def __init__(self, ledger: Ledger, model: str, price: Price, run: str) -> None:
        self.ledger = ledger
        self.model = model
        self.price = price
        self.run = run
        self._reserved = 0.0
        self._lock = threading.Lock()

    def reserve(self, usd: float) -> None:
        with self._lock:
            self.ledger.check(self.price.provider, self._reserved + usd)
            self._reserved += usd

    def release(self, usd: float) -> None:
        with self._lock:
            self._reserved -= usd

    def settle(self, reserved_usd: float, usage: anthropic.types.Usage) -> float:
        """Swap a reservation for the real cost and return that cost."""
        usd = self.price.usd(usage.input_tokens, usage.output_tokens)
        with self._lock:
            self.ledger.record(
                provider=self.price.provider, model=self.model, run=self.run,
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, usd=usd,
            )  # fmt: skip
            self._reserved -= reserved_usd
        return usd


def call_model(
    client: anthropic.Anthropic, request: Mapping[str, Any]
) -> tuple[anthropic.types.Message, float]:
    """Return the reply and the wall time in ms of the attempt that succeeded.

    Retries only when the API turned the request away. A timed-out call may have been billed.
    """
    for wait in (*RETRY_WAITS_S, None):
        start = time.perf_counter()
        try:
            message = client.messages.create(**request)
            return message, (time.perf_counter() - start) * 1000
        except (
            anthropic.RateLimitError,
            anthropic.OverloadedError,
            anthropic.ServiceUnavailableError,
        ) as e:
            if wait is None:
                raise
            wait = max(wait, float(e.response.headers.get("retry-after", 0)))
            retries.note("anthropic", str(request.get("model")), e.status_code, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def answer_question(
    client: anthropic.Anthropic,
    question: Question,
    chunks: list[ContextChunk],
    settings: Answering,
    budget: Budget,
    style: Style | None = None,
) -> Answer | Failure:
    """Make at most one billed call. Raises SpendCapExceeded before a call that could pass it."""
    style = style or MARKER_STYLE
    id_ = question.question_id
    request = style.build(question.question, chunks, settings)
    if (bound := max_input_tokens(request)) > MAX_PROMPT_TOKENS:
        return Failure(question_id=id_, reason="prompt_too_large", detail=f"up to {bound} tokens")

    reserved = worst_case_usd(request, budget.price)
    budget.reserve(reserved)
    try:
        message, latency_ms = call_model(client, request)
    except anthropic.APIStatusError as e:
        budget.release(reserved)
        return Failure(question_id=id_, reason=type(e).__name__, detail=e.message)
    except anthropic.APIError as e:  # no response: may be billed, so the reservation stays
        return Failure(question_id=id_, reason=type(e).__name__, detail=e.message)

    usage = message.usage
    usd = budget.settle(reserved, usage)
    spent = {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens, "usd": usd}
    reply = "".join(block.text for block in message.content if block.type == "text")
    if message.stop_reason != "end_turn":
        category = message.stop_details.category if message.stop_details else None
        return Failure(
            question_id=id_, reason=str(message.stop_reason), detail=category or reply, **spent
        )
    try:
        sentences, abstained = style.parse(reply, chunks)
    except (ValueError, KeyError, TypeError) as e:
        return Failure(question_id=id_, reason="unreadable_reply", detail=str(e), **spent)
    if not sentences and not abstained:
        return Failure(question_id=id_, reason="empty_reply", detail=reply, **spent)
    return Answer(
        question_id=id_, sentences=sentences, abstained=abstained, context=chunks,
        model=settings.model, latency_ms=latency_ms, raw=reply, **spent,
    )  # fmt: skip


STYLES = {
    "markers": Style("markers", build_request, parse_reply),
    "markers-match": Style("markers-match", build_match_request, parse_reply),
    "markers-strict": Style("markers-strict", build_strict_match_request, parse_reply),
    "markers-commit": Style("markers-commit", build_commit_request, parse_reply),
    "quotes": Style("quotes", build_quotes_request, parse_quotes_reply),
    "quotes-full": Style("quotes-full", build_quotes_full_request, parse_quotes_reply),
    "quotes-infer": Style("quotes-infer", build_quotes_infer_request, parse_quotes_reply),
}
MARKER_STYLE = STYLES["markers"]


# --- Run ---


def load_contexts(run: Mapping[str, Retrieval], k: int) -> dict[str, list[ContextChunk]]:
    """The top k whole documents of every retrieval, keyed by question id."""
    wanted = {doc_id for r in run.values() for doc_id in r.doc_ids[:k]}
    chunks = {
        d.doc_id: ContextChunk(chunk_id=d.doc_id, doc_id=d.doc_id, title=d.title, text=d.content)
        for d in iter_documents()
        if d.doc_id in wanted
    }
    if missing := wanted - chunks.keys():
        raise ValueError(f"{len(missing)} retrieved documents are not in the corpus")
    return {id_: [chunks[d] for d in r.doc_ids[:k]] for id_, r in run.items()}


def load_rankings(path: Path) -> dict[str, list[str]]:
    """A chunk ranking file: one JSON object per line with question_id and chunk_ids."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["question_id"]: r["chunk_ids"] for r in rows}


def chunk_contexts(
    rankings: Mapping[str, Sequence[str]], chunks: Mapping[str, Chunk], budget: int
) -> dict[str, list[ContextChunk]]:
    """The best chunks of every ranking up to `budget` tokens, the last one cut to fit."""
    contexts = {}
    for id_, ranked in rankings.items():
        if missing := [c for c in ranked if c not in chunks]:
            raise ValueError(f"{id_}: {len(missing)} ranked chunks are not in the chunk set")
        taken = fill_budget((chunks[c] for c in ranked), budget)
        contexts[id_] = [
            ContextChunk(chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title, text=c.text)
            for c in taken
        ]
    return contexts


def document_headers(strategy: str) -> dict[str, str]:
    """Each document's metadata header (D25), for the subset's or the full corpus's chunks."""
    if strategy.endswith("-full"):
        from enterprise_qa.full_corpus import full_headers

        return full_headers()
    from enterprise_qa.meta_eval import headers

    return headers()


def with_metadata(
    contexts: Mapping[str, Sequence[ContextChunk]], heads: Mapping[str, str]
) -> dict[str, list[ContextChunk]]:
    """The same chunks with their document's header after the title. The header is shown on
    top of the token budget, which counts chunk text only."""
    return {
        id_: [c.model_copy(update={"title": f"{c.title}\n{heads[c.doc_id]}"}) for c in ctx]
        for id_, ctx in contexts.items()
    }


def hide_evidence(
    rankings: Mapping[str, Sequence[str]],
    chunks: Mapping[str, Chunk],
    hidden: Mapping[str, Iterable[str]],
) -> dict[str, list[str]]:
    """Each ranking without the chunks of the documents hidden for its question."""
    out = {}
    for id_, ranked in rankings.items():
        gone = set(hidden.get(id_, ()))
        out[id_] = [c for c in ranked if chunks[c].doc_id not in gone]
    return out


def chunk_output_path(
    directory: Path,
    name: str,
    split: str,
    contexts: Mapping[str, Sequence[ContextChunk]],
    settings: Answering,
    budget: int,
    style: Style | None = None,
) -> Path:
    """Like output_path, keyed by the exact chunks shown instead of the top k documents."""
    style = style or MARKER_STYLE
    sample = ContextChunk(chunk_id="c", doc_id="d", title="title", text="text")
    parts = [
        style.build("question", [sample, sample], settings),
        sorted((id_, [(c.chunk_id, len(c.text)) for c in ctx]) for id_, ctx in contexts.items()),
    ]
    key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]
    tag = "" if style is MARKER_STYLE else f"-{style.name}"
    return directory / (
        f"{name}-{split}-{settings.model}-{settings.effort}-b{budget}{tag}-{key}.jsonl"
    )


def output_path(
    directory: Path, name: str, split: str, run: Mapping[str, Retrieval], settings: Answering
) -> Path:
    """A file name that changes with the model settings, the prompt, k or the retrieved ids."""
    sample = ContextChunk(chunk_id="c", doc_id="d", title="title", text="text")
    parts = [
        build_request("question", [sample, sample], settings),
        sorted((id_, r.doc_ids[: settings.top_k]) for id_, r in run.items()),
    ]
    key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]
    return directory / (
        f"{name}-{split}-{settings.model}-{settings.effort}-k{settings.top_k}-{key}.jsonl"
    )


def failures_path(answers: Path) -> Path:
    return answers.with_suffix(".failures.jsonl")


def read_jsonl[T: Answer | Failure](path: Path, schema: type[T]) -> dict[str, T]:
    if not path.exists():
        return {}
    # Document text can hold characters that splitlines() would also treat as line ends.
    lines = path.read_text().split("\n")
    rows = [schema.model_validate_json(line) for line in lines if line]
    return {row.question_id: row for row in rows}


def answer_all(
    client: anthropic.Anthropic,
    questions: Iterable[Question],
    contexts: Mapping[str, list[ContextChunk]],
    settings: Answering,
    budget: Budget,
    path: Path,
    workers: int,
    style: Style | None = None,
) -> None:
    """Answer the questions missing from path, saving each result as soon as it arrives."""
    done = read_jsonl(path, Answer)
    pending = [q for q in questions if q.question_id not in done]
    retried = {q.question_id for q in pending}
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = [f for id_, f in read_jsonl(failures_path(path), Failure).items() if id_ not in retried]
    failures_path(path).write_text("".join(f.model_dump_json() + "\n" for f in kept))

    stopped = threading.Event()
    write_lock = threading.Lock()

    def work(question: Question) -> None:
        if stopped.is_set():
            return
        try:
            result = answer_question(
                client, question, contexts[question.question_id], settings, budget, style
            )
        except BaseException:
            stopped.set()
            raise
        target = path if isinstance(result, Answer) else failures_path(path)
        with write_lock, target.open("a") as f:
            f.write(result.model_dump_json() + "\n")

    with ThreadPoolExecutor(workers) as pool:
        try:
            for _ in tqdm(pool.map(work, pending), total=len(pending), unit="q"):
                pass
        finally:
            stopped.set()  # calls in flight still finish and are saved


# --- Reporting ---


def format_plan(
    questions: Sequence[Question],
    contexts: Mapping[str, list[ContextChunk]],
    settings: Answering,
    price: Price,
    path: Path,
    style: Style | None = None,
) -> str:
    style = style or MARKER_STYLE
    done = read_jsonl(path, Answer)
    requests = [
        style.build(q.question, contexts[q.question_id], settings)
        for q in questions
        if q.question_id not in done
    ]
    allowed = [r for r in requests if max_input_tokens(r) <= MAX_PROMPT_TOKENS]
    tokens = round(sum(len(prompt_text(r)) for r in allowed) / CHARS_PER_TOKEN)
    worst = sum(worst_case_usd(r, price) for r in allowed)
    return "\n".join(
        [
            f"questions: {len(questions)} ({len(questions) - len(requests)} already answered)",
            f"calls to make: {len(allowed)} to {settings.model}, effort {settings.effort}",
            f"refused as too large: {len(requests) - len(allowed)}",
            f"estimated input tokens: {tokens:,} (${price.usd(tokens, 0):.4f})",
            f"worst-case cost: ${worst:.4f}",
            f"output: {path}",
        ]
    )


def count_input_tokens(
    client: anthropic.Anthropic,
    questions: Sequence[Question],
    contexts: Mapping[str, list[ContextChunk]],
    settings: Answering,
    price: Price,
    path: Path,
    style: Style,
) -> str:
    """Exact prompt tokens of the calls still to make, from the token counting endpoint (free,
    but rate limited), and their input cost. Output tokens are unknown until the calls run."""
    done = read_jsonl(path, Answer)
    total = 0
    for q in questions:
        if q.question_id in done:
            continue
        r = style.build(q.question, contexts[q.question_id], settings)
        total += client.messages.count_tokens(
            model=r["model"], system=r["system"], messages=r["messages"]
        ).input_tokens
    return f"exact input tokens: {total:,} (${price.usd(total, 0):.4f} at {settings.model})"


def format_summary(questions: Sequence[Question], path: Path) -> str:
    """Totals over the stored results of the chosen questions, from this and earlier runs."""
    ids = {q.question_id for q in questions}
    answers = [a for id_, a in read_jsonl(path, Answer).items() if id_ in ids]
    failures = [f for id_, f in read_jsonl(failures_path(path), Failure).items() if id_ in ids]
    abstained = [a for a in answers if a.abstained]
    rows = [*answers, *failures]
    unknown = sum(
        c.chunk_id.startswith(UNKNOWN_BLOCK)
        for a in answers
        for s in a.sentences
        for c in s.citations
    )
    lines = [
        f"answered: {len(answers) - len(abstained)}",
        f"abstained: {len(abstained)} ({sum(bool(a.sentences) for a in abstained)} with text)",
        f"failed: {len(failures)} {dict(Counter(f.reason for f in failures)) or ''}".rstrip(),
        f"not attempted: {len(ids) - len(rows)}",
        f"citations to unknown blocks: {unknown}",
        f"tokens: {sum(r.input_tokens for r in rows):,} in, "
        f"{sum(r.output_tokens for r in rows):,} out",
        f"cost: ${sum(r.usd for r in rows):.4f}",
    ]
    if latencies := [a.latency_ms for a in answers]:
        p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
        lines.append(f"latency: P50 {p50:,.0f} ms, P95 {p95:,.0f} ms")
    return "\n".join([*lines, f"output: {path}"])


def choose_questions(
    questions: Iterable[Question], split_ids: Iterable[str], limit: int | None, ids: Path | None
) -> list[Question]:
    """The questions of one split in id order, cut to the first few or to the ids in a file."""
    allowed = set(split_ids)
    if ids:
        wanted = read_subset(ids)
        if outside := len(wanted - allowed):
            raise SystemExit(f"{ids} lists {outside} ids that are not in the chosen split")
        allowed = wanted
    return [q for q in questions if q.question_id in allowed][:limit]


def connect() -> anthropic.Anthropic:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Add it to .env")
    return anthropic.Anthropic(max_retries=0, timeout=TIMEOUT_S)  # call_model does the retries


def connect_async() -> anthropic.AsyncAnthropic:
    """The same client without blocking, for the app."""
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Add it to .env")
    return anthropic.AsyncAnthropic(max_retries=0, timeout=TIMEOUT_S)  # the app retries


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Answer questions from retrieved documents")
    parser.add_argument("retrieval", type=Path, help="retrieval run, one JSON object per line")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    some = parser.add_mutually_exclusive_group()
    some.add_argument("--limit", type=int, metavar="N", help="only the first N questions")
    some.add_argument("--ids", type=Path, metavar="FILE", help="question ids, one per line")
    parser.add_argument("--chunks", choices=sorted([*STRATEGIES, "blocks-400-extras-full"]),
                        help="the run ranks these chunks (-full: all documents, E37)")  # fmt: skip
    parser.add_argument("--budget", type=int, help="context tokens, with --chunks (config default)")
    parser.add_argument(
        "--style", choices=sorted(STYLES), default="markers", help="how to cite (with --chunks)"
    )
    parser.add_argument("--workers", type=int, default=4, help="calls in flight at once")
    parser.add_argument(
        "--effort", choices=("low", "medium", "high"), help="override the config effort"
    )
    parser.add_argument("--model", help="override the config model (needs a [prices] entry)")
    parser.add_argument("--dry-run", action="store_true", help="show size and cost, call nothing")
    parser.add_argument(
        "--count-tokens", action="store_true",
        help="with --dry-run: exact input tokens from Anthropic's token counting (free)",
    )  # fmt: skip
    parser.add_argument(
        "--repeat", type=int, default=1, metavar="N",
        help="the Nth answer to the same prompts, in its own file (regression suite)",
    )  # fmt: skip
    parser.add_argument(
        "--metadata", action="store_true",
        help="each block's metadata header (source, author, dates, project...) after its title",
    )  # fmt: skip
    hide = parser.add_mutually_exclusive_group()
    hide.add_argument(
        "--hide-evidence", action="store_true", help="hidden-evidence questions, gold hidden (D12)"
    )
    hide.add_argument(
        "--hide-all-evidence", action="store_true",
        help="every dev question with gold documents, its gold hidden (E26)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if (args.hide_evidence or args.hide_all_evidence) and (args.split != "dev" or not args.chunks):
        raise SystemExit("--hide-evidence needs --chunks and the dev split")
    if args.metadata and not args.chunks:
        raise SystemExit("--metadata needs --chunks")

    config = load_config()
    settings, price = config.answering, config.prices[config.answering.model]
    if args.effort:
        settings = settings.model_copy(update={"effort": args.effort})
    if args.model:
        if args.model not in config.prices:
            raise SystemExit(f"no price for {args.model} in config.toml")
        settings, price = (
            settings.model_copy(update={"model": args.model}),
            config.prices[args.model],
        )
    questions = choose_questions(load_questions(), load_split()[args.split], args.limit, args.ids)
    name = args.retrieval.stem
    hidden = {h.question_id: h.hidden_doc_ids for h in load_hidden_evidence()}
    if args.hide_evidence:
        questions = [q for q in questions if q.question_id in hidden]
        name += "-hidden"
    if args.hide_all_evidence:
        hidden = {q.question_id: q.gold_doc_ids for q in questions if q.gold_doc_ids}
        questions = [q for q in questions if q.question_id in hidden]
        name += "-hiddenall"
    if args.repeat > 1:
        name += f"-r{args.repeat}"
    if args.chunks:
        rankings = load_rankings(args.retrieval)
        if missing := sum(q.question_id not in rankings for q in questions):
            raise SystemExit(f"{args.retrieval} has no ranking for {missing} of the questions")
        chunks = {c.chunk_id: c for c in load_chunks(args.chunks)}
        wanted = {q.question_id: rankings[q.question_id] for q in questions}
        if args.hide_evidence or args.hide_all_evidence:
            wanted = hide_evidence(wanted, chunks, hidden)
        budget = args.budget or settings.context_tokens
        contexts = chunk_contexts(wanted, chunks, budget)
        if args.metadata:
            contexts = with_metadata(contexts, document_headers(args.chunks))
            name += "-meta"
        path = chunk_output_path(
            config.paths.cache / "answers",
            name,
            args.split,
            contexts,
            settings,
            budget,
            STYLES[args.style],
        )
    else:
        run = load_run(args.retrieval)
        if missing := sum(q.question_id not in run for q in questions):
            raise SystemExit(f"{args.retrieval} has no retrieval for {missing} of the questions")
        path = output_path(config.paths.cache / "answers", name, args.split, run, settings)
        contexts = load_contexts(
            {q.question_id: run[q.question_id] for q in questions}, settings.top_k
        )

    if args.dry_run:
        print(format_plan(questions, contexts, settings, price, path, STYLES[args.style]))
        if args.count_tokens:
            print(count_input_tokens(connect(), questions, contexts, settings, price, path,
                                     STYLES[args.style]))  # fmt: skip
        return

    client = connect()
    ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
    budget = Budget(ledger, settings.model, price, run=path.stem)
    try:
        answer_all(
            client, questions, contexts, settings, budget, path, args.workers,
            STYLES[args.style],
        )  # fmt: skip
    except SpendCapExceeded as e:
        print(format_summary(questions, path))
        raise SystemExit(f"stopped: {e}") from e
    print(format_summary(questions, path))


if __name__ == "__main__":
    main()
