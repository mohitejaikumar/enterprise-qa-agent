"""Gate F: checking citations after the answer is written (EVALS E18).

    uv run python -m enterprise_qa.citing quotes ANSWERS.jsonl             # B: drop failed quotes
    uv run python -m enterprise_qa.citing verify ANSWERS.jsonl [--dry-run] # C: LLM verifier
    uv run python -m enterprise_qa.citing attach ANSWERS.jsonl [--dry-run] # D: quotes afterwards
    uv run python -m enterprise_qa.citing conditions ANSWERS.jsonl [--dry-run] # V: near matches
    uv run python -m enterprise_qa.citing sufficiency ANSWERS.jsonl [--dry-run] # S: enough context?
    uv run python -m enterprise_qa.citing flags ANSWERS.jsonl JUDGED.jsonl [--verdicts FILE]

B. The answer cites with word-for-word quotes (`answering --style quotes`). The check is a
   string match, with the judge's own rule: a quote must be non-empty and occur exactly in the
   cited chunk's text. A citation that fails is removed; a sentence whose citations all fail is
   removed. Sentences without citations stay, because only a model can tell a claim from a
   lead-in. If nothing is left, the answer becomes an abstention.
C. A second model (Claude Haiku 5.5) reads each answer's sentences with the blocks they cite and
   calls each one supported, partial, unsupported or no_claim. Unsupported sentences are removed.
   Partial ones stay and would be flagged in the app.
D. The answer is written as before, with block numbers (`--style markers`). A second call shows
   Haiku the cited blocks and the sentences, and asks for a word-for-word quote per citation.
   The text never changes; a citation without a quote that passes the check would be shown
   without a snippet. The app can show the answer first and the snippets when this call returns.
V. A second call lists the conditions the question sets (who, what, where, when) and checks each
   against the blocks the answer cites. If one is contradicted, the answer was built from a near
   match and becomes an abstention (E26).
S. Before reading the answer, a second call judges whether all the blocks the answer was written
   from are sufficient, partial, insufficient or conflicting. Only "insufficient" declines (E27).

Each command writes a new answers file next to its input, with a suffix, so the judge scores it
like any other run. `flags` scores the checks as detectors of the judge's verdicts on the
unchanged answers: how many flagged sentences the judge also found unsupported, and how many of
the judge's unsupported sentences were flagged.
"""

import argparse
import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from enterprise_qa.answering import Budget, call_model, connect, read_jsonl, worst_case_usd
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.schemas import Answer, Citation
from enterprise_qa.spend import Ledger

VERDICTS = ("supported", "partial", "unsupported", "no_claim")
SECOND_CALL_MAX_TOKENS = 4_000
ATTACH_MAX_TOKENS = 8_000  # 15 of 290 answers, with 21 to 58 citations, passed 4,000 (E21)

VERIFY_PROMPT = """\
You check an answer against its sources. The message holds numbered context blocks, then the
answer's sentences, each with the blocks it cites. For each sentence, read only the blocks it
cites and give one verdict:

- supported: the cited blocks state everything the sentence says.
- partial: the cited blocks support part of the sentence; something in it is not in them.
- unsupported: the cited blocks do not support the sentence, or contradict it, or it cites none.
- no_claim: the sentence states nothing checkable (a lead-in such as "The steps are:"), or only
  says that the context lacks something.

Check names, numbers, dates and who said or did what. Do not use outside knowledge.
"""

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                },
                "required": ["sentence", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def quote_ok(citation: Citation, chunks: Mapping[str, str]) -> bool:
    """The judge's rule: a non-empty quote found word for word in the cited chunk's text."""
    text = chunks.get(citation.chunk_id)
    quote = citation.quote or ""
    return text is not None and bool(quote.strip()) and quote in text


def drop_failed_quotes(answer: Answer) -> Answer:
    """Remove citations whose quote fails, and sentences left with none of their citations."""
    chunks = {c.chunk_id: c.text for c in answer.context}
    kept = []
    for sentence in answer.sentences:
        good = [c for c in sentence.citations if quote_ok(c, chunks)]
        if sentence.citations and not good:
            continue
        kept.append(sentence.model_copy(update={"citations": good}))
    return answer.model_copy(update={"sentences": kept, "abstained": answer.abstained or not kept})


# --- Model calls over answers (C and D) ---


class CallRow(BaseModel):
    """One second call about one answer, with its cost. A failed call keeps its error."""

    question_id: str
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    latency_ms: float = 0.0
    error: str = ""
    answer_hash: str = ""  # of the answer the call was about; empty in rows written before it


def content_hash(answer: Answer) -> str:
    """Changes when the answer's sentences, abstention or context change."""
    content = answer.model_dump_json(include={"sentences", "abstained", "context"})
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def read_rows[R: CallRow](path: Path, schema: type[R]) -> dict[str, R]:
    """The last row per question, so a retried error replaces the failed one."""
    if not path.exists():
        return {}
    rows = (schema.model_validate_json(line) for line in path.read_text().splitlines() if line)
    return {r.question_id: r for r in rows}


def cited_blocks(answer: Answer) -> tuple[str, str]:
    """Only the cited blocks, under their numbers in the answer's context, and the sentences
    with the numbers they cite."""
    number = {c.chunk_id: n for n, c in enumerate(answer.context, start=1)}
    cited = sorted({number[c.chunk_id] for s in answer.sentences for c in s.citations
                    if c.chunk_id in number})  # fmt: skip
    blocks = "\n\n".join(
        f'<block number="{n}">\nTitle: {answer.context[n - 1].title}\n\n'
        f"{answer.context[n - 1].text}\n</block>"
        for n in cited
    )
    lines = []
    for i, s in enumerate(answer.sentences, start=1):
        cites = ", ".join(str(number[c.chunk_id]) for c in s.citations if c.chunk_id in number)
        lines.append(f"S{i} (cites: {cites or 'none'}): {s.text}")
    return blocks, "\n".join(lines)


def schema_request(
    model: str,
    effort: str,
    system: str,
    schema: dict[str, Any],
    content: str,
    max_tokens: int = SECOND_CALL_MAX_TOKENS,
) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        "system": system,
        "messages": [{"role": "user", "content": content}],
    }


def call_all[R: CallRow](
    kind: str,
    answers_path: Path,
    out: Path,
    schema: type[R],
    build: Callable[[Answer, str, str], dict[str, Any]],
    read: Callable[[str, Answer], dict[str, Any]],
    workers: int,
    dry_run: bool,
    abstentions: bool = False,
) -> Path:
    """One call per answer with sentences (and abstentions, if asked); `read` turns the reply
    into the row's fields.

    A rerun skips answers that have a row without an error for the same answer. A row from
    before answer_hash existed is trusted.
    """
    config = load_config()
    settings = config.answering
    price = config.prices[settings.model]
    answers = [a for a in read_jsonl(answers_path, Answer).values()
               if a.sentences or (abstentions and a.context)]  # fmt: skip
    rows = read_rows(out, schema)

    def fresh(a: Answer) -> bool:
        row = rows.get(a.question_id)
        return bool(row and not row.error and row.answer_hash in ("", content_hash(a)))

    todo = [a for a in answers if not fresh(a)]
    requests = {a.question_id: build(a, settings.model, settings.effort) for a in todo}
    if dry_run:
        chars = sum(len(r["system"]) + len(r["messages"][0]["content"]) for r in requests.values())
        worst = sum(worst_case_usd(r, price) for r in requests.values())
        print(
            f"{len(todo)} of {len(answers)} answers to call, about {chars / 2.5:,.0f} input "
            f"tokens (${price.usd(round(chars / 2.5), 0):.3f}), worst case ${worst:.2f}"
        )
        return out
    client = connect()
    budget = Budget(Ledger(config.spend.ledger, config.spend.caps_usd), settings.model, price,
                    run=f"{kind} {answers_path.stem}")  # fmt: skip
    lock = threading.Lock()

    def work(answer: Answer) -> None:
        request = requests[answer.question_id]
        reserved = worst_case_usd(request, price)
        budget.reserve(reserved)
        message, latency_ms = call_model(client, request)
        usd = budget.settle(reserved, message.usage)
        reply = "".join(b.text for b in message.content if b.type == "text")
        row = schema(question_id=answer.question_id, input_tokens=message.usage.input_tokens,
                     output_tokens=message.usage.output_tokens, usd=usd,
                     latency_ms=latency_ms, answer_hash=content_hash(answer))  # fmt: skip
        try:
            if message.stop_reason != "end_turn":
                raise ValueError(f"stop reason {message.stop_reason}")
            row = row.model_copy(update=read(reply, answer))
        except (ValueError, KeyError, TypeError) as e:
            row.error = str(e)
        with lock, out.open("a") as f:
            f.write(row.model_dump_json() + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    rows = read_rows(out, schema)
    errors = sum(bool(r.error) for r in rows.values())
    print(f"{len(rows)} answers called, {errors} errors, "
          f"${sum(r.usd for r in rows.values()):.4f}, wrote {out}")  # fmt: skip
    return out


# --- C: verifier ---


class Verdicts(CallRow):
    verdicts: list[str] = []  # one per sentence of the answer, in order


def verify_request(answer: Answer, model: str, effort: str) -> dict[str, Any]:
    blocks, lines = cited_blocks(answer)
    content = f"{blocks}\n\nSentences:\n{lines}"
    return schema_request(model, effort, VERIFY_PROMPT, VERIFY_SCHEMA, content)


def read_verdicts(reply: str, sentences: int) -> list[str]:
    data = json.loads(reply)
    found = {v["sentence"]: v["verdict"] for v in data["verdicts"]}
    if missing := [i for i in range(1, sentences + 1) if i not in found]:
        raise ValueError(f"no verdict for sentences {missing}")
    return [found[i] for i in range(1, sentences + 1)]


def read_verdict_rows(path: Path) -> dict[str, Verdicts]:
    return read_rows(path, Verdicts)


def failed_quote_sentences(answer: Answer) -> set[int]:
    """1-based numbers of sentences with at least one citation whose quote fails."""
    chunks = {c.chunk_id: c.text for c in answer.context}
    return {
        i
        for i, s in enumerate(answer.sentences, start=1)
        if any(not quote_ok(c, chunks) for c in s.citations)
    }


def verdicts_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.verdicts.jsonl")


def verify_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    def read(reply: str, answer: Answer) -> dict[str, Any]:
        return {"verdicts": read_verdicts(reply, len(answer.sentences))}

    return call_all("verify", answers_path, verdicts_path(answers_path), Verdicts,
                    verify_request, read, workers, dry_run)  # fmt: skip


# --- D: quotes found after the answer is written ---

ATTACH_PROMPT = """\
You find the evidence for an answer that is already written. The message holds numbered context
blocks, then the answer's sentences, each with the blocks it cites. For each sentence and each
block it cites, copy into `quote` the shortest passage of that block that supports the sentence,
or the part of the sentence that this block supports.

- Copy word for word, exactly as written in the block: no ellipses, no changed words or
  punctuation, no passages joined together. For two separate parts, give two quotes.
- Do not rewrite or judge the sentence. If a cited block supports nothing in the sentence, give
  no quote for that block.
- Give no quotes for a sentence that cites no block.
"""

ATTACH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "block": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["sentence", "block", "quote"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["quotes"],
    "additionalProperties": False,
}


class FoundQuote(BaseModel):
    sentence: int  # 1-based
    block: int  # the block's number in the answer's context
    quote: str


class Quotes(CallRow):
    quotes: list[FoundQuote] = []


def attach_request(answer: Answer, model: str, effort: str) -> dict[str, Any]:
    blocks, lines = cited_blocks(answer)
    content = f"{blocks}\n\nSentences:\n{lines}"
    return schema_request(model, effort, ATTACH_PROMPT, ATTACH_SCHEMA, content, ATTACH_MAX_TOKENS)


def read_quotes(reply: str) -> list[FoundQuote]:
    return [FoundQuote.model_validate(q) for q in json.loads(reply)["quotes"]]


def attach_quotes(answer: Answer, quotes: Sequence[FoundQuote]) -> Answer:
    """The same sentences and cited chunks, now with quotes.

    A cited chunk with several quotes becomes several citations of it. One with no quote gets
    an empty one, which fails like a wrong quote: the app would show it without a snippet.
    Quotes of blocks the sentence does not cite are ignored, so citations never change.
    """
    number = {c.chunk_id: n for n, c in enumerate(answer.context, start=1)}
    found: dict[tuple[int, int], list[str]] = {}
    for q in quotes:
        found.setdefault((q.sentence, q.block), []).append(q.quote)
    sentences = []
    for i, s in enumerate(answer.sentences, start=1):
        citations = []
        for c in s.citations:
            texts = found.get((i, number.get(c.chunk_id, 0)), [""])
            citations += [Citation(chunk_id=c.chunk_id, quote=t) for t in dict.fromkeys(texts)]
        sentences.append(s.model_copy(update={"citations": citations}))
    return answer.model_copy(update={"sentences": sentences})


def quotes_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.quotes.jsonl")


def attach_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    def read(reply: str, answer: Answer) -> dict[str, Any]:
        return {"quotes": read_quotes(reply)}

    return call_all("attach", answers_path, quotes_path(answers_path), Quotes,
                    attach_request, read, workers, dry_run)  # fmt: skip


# --- V: does the answer's source meet the question's conditions? ---

CONDITIONS_PROMPT = """\
You check whether an answer is about the thing the question asks about. The message holds the
question, the answer, and the numbered blocks the answer cites.

1. List each condition the question sets on what it asks about, in the question's own words:
   who (company, customer, team, person), what (product, incident, ticket, document, version),
   where (region, environment, location) and when (date, month, time of day).
2. For each condition, read the cited blocks and give one status:
   - met: the blocks show that what the answer is about meets the condition.
   - contradicted: the blocks show that it does not. For example, the question asks about a
     customer in Europe and the cited customer is in us-east-1.
   - not_stated: the blocks do not say either way.
3. Judge only these conditions, not whether the answer's facts are right. Use only the blocks.
"""

CONDITIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "conditions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string"},
                    "status": {"type": "string", "enum": ["met", "contradicted", "not_stated"]},
                    "evidence": {"type": "string"},
                },
                "required": ["condition", "status", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["conditions"],
    "additionalProperties": False,
}


class Condition(BaseModel):
    condition: str
    status: str
    evidence: str


class Conditions(CallRow):
    conditions: list[Condition] = []


def conditions_request(answer: Answer, question: str, model: str, effort: str) -> dict[str, Any]:
    blocks, _ = cited_blocks(answer)
    content = f"Question: {question}\n\nAnswer:\n{answer.text}\n\n{blocks}"
    return schema_request(model, effort, CONDITIONS_PROMPT, CONDITIONS_SCHEMA, content)


def read_conditions(reply: str) -> list[Condition]:
    return [Condition.model_validate(c) for c in json.loads(reply)["conditions"]]


def decline_on_contradiction(answer: Answer, conditions: Sequence[Condition]) -> Answer:
    """An answer whose source contradicts a condition of the question becomes an abstention.

    The app would say the documents found do not cover the question and name what differs;
    `raw` keeps that note.
    """
    broken = [c for c in conditions if c.status == "contradicted"]
    if not broken or answer.abstained:
        return answer
    note = "; ".join(f"{c.condition}: {c.evidence}" for c in broken)
    return answer.model_copy(update={"sentences": [], "abstained": True,
                                     "raw": f"closest match differs. {note}"})  # fmt: skip


def conditions_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.conditions.jsonl")


def conditions_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    questions = {q.question_id: q.question for q in load_questions()}

    def build(answer: Answer, model: str, effort: str) -> dict[str, Any]:
        return conditions_request(answer, questions[answer.question_id], model, effort)

    def read(reply: str, answer: Answer) -> dict[str, Any]:
        return {"conditions": read_conditions(reply)}

    return call_all("conditions", answers_path, conditions_path(answers_path), Conditions,
                    build, read, workers, dry_run)  # fmt: skip


# --- S: is the context enough to answer, judged before the answer is read? ---

SUFFICIENCY_PROMPT = """\
You decide whether numbered context blocks hold enough to answer a question. You do not see any
answer. Read the question and every block, then give one verdict:

- sufficient: the blocks state everything needed to answer the question fully.
- partial: they answer part of the question; something it asks for is missing.
- insufficient: they do not answer it. This includes blocks about a similar but different thing
  than the question describes: another company, customer, incident, product, version, place or
  time.
- conflicting: the blocks give different answers to the question.

Put what is missing, or what conflicts, in `note`. Use only the blocks.
"""

SUFFICIENCY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["sufficient", "partial", "insufficient", "conflicting"],
        },
        "note": {"type": "string"},
    },
    "required": ["verdict", "note"],
    "additionalProperties": False,
}


class Sufficiency(CallRow):
    verdict: str = ""
    note: str = ""


def sufficiency_request(answer: Answer, question: str, model: str, effort: str) -> dict[str, Any]:
    """The question and all the blocks the answer was written from, numbered as it saw them."""
    blocks = "\n\n".join(
        f'<block number="{n}">\nTitle: {c.title}\n\n{c.text}\n</block>'
        for n, c in enumerate(answer.context, start=1)
    )
    content = f"{blocks}\n\nQuestion: {question}"
    return schema_request(model, effort, SUFFICIENCY_PROMPT, SUFFICIENCY_SCHEMA, content)


def decline_when_insufficient(answer: Answer, row: Sufficiency) -> Answer:
    """Only "insufficient" declines. Partial and conflicting answers stay, so this is no veto
    on answers that already say what is missing."""
    if row.verdict != "insufficient" or answer.abstained:
        return answer
    return answer.model_copy(update={"sentences": [], "abstained": True,
                                     "raw": f"insufficient context. {row.note}"})  # fmt: skip


def sufficiency_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.sufficiency.jsonl")


def sufficiency_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    questions = {q.question_id: q.question for q in load_questions()}

    def build(answer: Answer, model: str, effort: str) -> dict[str, Any]:
        return sufficiency_request(answer, questions[answer.question_id], model, effort)

    def read(reply: str, answer: Answer) -> dict[str, Any]:
        return Sufficiency.model_validate_json(
            json.dumps({"question_id": answer.question_id, **json.loads(reply)})
        ).model_dump(include={"verdict", "note"})

    return call_all("sufficiency", answers_path, sufficiency_path(answers_path), Sufficiency,
                    build, read, workers, dry_run, abstentions=True)  # fmt: skip


def drop_unsupported(answer: Answer, verdicts: Sequence[str]) -> Answer:
    kept = [s for s, v in zip(answer.sentences, verdicts, strict=True) if v != "unsupported"]
    return answer.model_copy(update={"sentences": kept, "abstained": answer.abstained or not kept})


# --- Writing variants and scoring the flags ---


def write_variant(answers_path: Path, suffix: str, change) -> Path:
    answers = read_jsonl(answers_path, Answer)
    out = answers_path.with_name(f"{answers_path.stem}-{suffix}.jsonl")
    rows = [change(a) for a in answers.values()]
    out.write_text("".join(a.model_dump_json() + "\n" for a in rows))
    changed = sum(new != old for new, old in zip(rows, answers.values(), strict=True))
    removed = sum(len(o.sentences) - len(n.sentences)
                  for n, o in zip(rows, answers.values(), strict=True))  # fmt: skip
    print(f"{out.name}: {changed} of {len(rows)} answers changed, {removed} sentences removed")
    return out


def flag_scores(
    answers: Mapping[str, Answer],
    judged: Mapping[str, Mapping[str, Any]],
    flagged: Mapping[str, set[int]],
) -> dict[str, float]:
    """Flags (1-based sentence numbers) against the judge's sentence verdicts.

    The judge marks a sentence a claim (supported or unsupported), an absence statement or
    no claim; only claims count here.
    """
    hits = flags = misses = 0
    for qid, answer in answers.items():
        rows = {int(s["id"][1:]): s for s in judged[qid]["sentences"]}
        for i in range(1, len(answer.sentences) + 1):
            verdict = rows.get(i, {}).get("verdict")
            if verdict not in ("supported", "unsupported"):
                continue
            bad, flag = verdict == "unsupported", i in flagged.get(qid, set())
            flags += flag
            hits += flag and bad
            misses += bad and not flag
    return {
        "flagged": flags,
        "judge_unsupported": hits + misses,
        "precision": hits / flags if flags else 0.0,
        "recall": hits / (hits + misses) if hits + misses else 0.0,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Gate F: citation checks after answering")
    commands = cli.add_subparsers(dest="command", required=True)
    quotes = commands.add_parser("quotes", help="B: drop citations whose quote fails")
    quotes.add_argument("answers", type=Path)
    verify = commands.add_parser("verify", help="C: LLM verifier, then drop unsupported")
    verify.add_argument("answers", type=Path)
    verify.add_argument("--workers", type=int, default=6)
    verify.add_argument("--dry-run", action="store_true")
    attach = commands.add_parser("attach", help="D: find quotes for an answer's citations")
    attach.add_argument("answers", type=Path)
    attach.add_argument("--workers", type=int, default=6)
    attach.add_argument("--dry-run", action="store_true")
    cond = commands.add_parser("conditions", help="V: decline when a condition is contradicted")
    cond.add_argument("answers", type=Path)
    cond.add_argument("--workers", type=int, default=6)
    cond.add_argument("--dry-run", action="store_true")
    suff = commands.add_parser("sufficiency", help="S: decline when the context is insufficient")
    suff.add_argument("answers", type=Path)
    suff.add_argument("--workers", type=int, default=6)
    suff.add_argument("--dry-run", action="store_true")
    flags = commands.add_parser("flags", help="score the checks against the judge's verdicts")
    flags.add_argument("answers", type=Path)
    flags.add_argument("judged", type=Path)
    flags.add_argument("--verdicts", type=Path, help="verifier verdicts; else quote checks")
    args = cli.parse_args()

    if args.command == "quotes":
        write_variant(args.answers, "quotes-drop", drop_failed_quotes)
    elif args.command == "verify":
        out = verify_all(args.answers, args.workers, args.dry_run)
        if args.dry_run:
            return
        rows = read_verdict_rows(out)

        def change(answer: Answer) -> Answer:
            row = rows.get(answer.question_id)
            if row is None or row.error or not answer.sentences:
                return answer
            return drop_unsupported(answer, row.verdicts)

        write_variant(args.answers, "verify-drop", change)
    elif args.command == "conditions":
        out = conditions_all(args.answers, args.workers, args.dry_run)
        if args.dry_run:
            return
        found = read_rows(out, Conditions)

        def check(answer: Answer) -> Answer:
            row = found.get(answer.question_id)
            if row is None or row.error:
                return answer  # a failed check leaves the answer as it was
            return decline_on_contradiction(answer, row.conditions)

        write_variant(args.answers, "conditions", check)
    elif args.command == "sufficiency":
        out = sufficiency_all(args.answers, args.workers, args.dry_run)
        if args.dry_run:
            return
        verdicts = read_rows(out, Sufficiency)

        def gate(answer: Answer) -> Answer:
            row = verdicts.get(answer.question_id)
            if row is None or row.error:
                return answer
            return decline_when_insufficient(answer, row)

        write_variant(args.answers, "sufficiency", gate)
    elif args.command == "attach":
        out = attach_all(args.answers, args.workers, args.dry_run)
        if args.dry_run:
            return
        found = read_rows(out, Quotes)

        def attach(answer: Answer) -> Answer:
            row = found.get(answer.question_id)
            if not answer.sentences:
                return answer
            # A failed call finds no quotes, so none of its citations would show a snippet.
            return attach_quotes(answer, row.quotes if row and not row.error else [])

        write_variant(args.answers, "attach", attach)
    else:
        answers = read_jsonl(args.answers, Answer)
        judged = {
            r["question_id"]: r for r in map(json.loads, args.judged.read_text().splitlines())
        }
        flagged: dict[str, set[int]] = {}
        if args.verdicts:
            for v in read_verdict_rows(args.verdicts).values():
                flagged[v.question_id] = {i for i, x in enumerate(v.verdicts, 1)
                                          if x in ("unsupported", "partial")}  # fmt: skip
        else:
            flagged = {qid: failed_quote_sentences(a) for qid, a in answers.items()}
        print(json.dumps(flag_scores(answers, judged, flagged), indent=2))


if __name__ == "__main__":
    main()
