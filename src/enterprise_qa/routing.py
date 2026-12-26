"""Answer by route: a sufficiency check (S2) reads the question and context before any answer,
and its verdict chooses how the answer is written (E28).

    uv run python -m enterprise_qa.routing check  ANSWERS.jsonl [--dry-run]  # S2 verdicts
    uv run python -m enterprise_qa.routing answer ANSWERS.jsonl [--routes R...] [--dry-run]

D29 keeps only the candidates route, the default of --routes. E28 measured all four.

ANSWERS is a run of the plain prompt (E17 style). It supplies the context each question was
answered from, and the answer kept on the "sufficient" route. Routes:

- sufficient: the plain answer stays.
- partial: a block is about the thing asked, but part of the answer is missing. The other
  chunks of the matched documents are added, up to EXTRA_TOKENS, and the plain prompt answers
  again. This is "retrieve again" for answers cut off by the context budget (E27 follow-up).
- versions: blocks about the same thing disagree across time. Blocks show their dates, and the
  answer gives the newest and names the older.
- candidates: several different things fit the question's description. The answer lists them
  instead of picking one.
- insufficient: no block is about the thing asked. The answer becomes an abstention.

S2 sees each block's source, author and dates, which the plain answer does not.
"""

import argparse
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from enterprise_qa.answering import (
    SYSTEM_PROMPT,
    Budget,
    Failure,
    Style,
    answer_question,
    build_request,
    connect,
    parse_reply,
    read_jsonl,
    worst_case_usd,
)
from enterprise_qa.chunking import Chunk, load_chunks
from enterprise_qa.citing import CallRow, call_all, read_rows, schema_request
from enterprise_qa.config import Answering, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.meta_eval import headers
from enterprise_qa.schemas import Answer, ContextChunk
from enterprise_qa.spend import Ledger

VERDICTS = ("sufficient", "partial", "versions", "candidates", "insufficient")
ROUTES = ("partial", "versions", "candidates", "insufficient")  # verdicts that change the answer
ADOPTED = ("candidates",)  # D29
CHUNKS = "blocks-400-extras"
EXTRA_TOKENS = 4_000  # added on the partial route; about 10 chunks of 400 tokens
META_FIELDS = ("Source", "Author", "Date", "Updated")

S2_PROMPT = """\
You decide, before anyone answers, whether numbered context blocks can answer a question. You see
no answer. Each block shows its source, author and dates.

First decide what the question asks about: one particular customer, incident, document,
proposal, ticket, change or meeting, described by its details. A block is about that thing if
it names it, or if it fits every detail the question gives. Wording may differ: "medium length
requests" can be a block's "mid-thread workload", and "about eight accelerators" can be "8 H100
equivalents". Judge what the thing is, not the words used. A block that fits only some details,
or that you would call the closest or best match, is not about it.

Then give one verdict:
- sufficient: a block is about the thing, and the blocks state everything the question asks.
- partial: a block is about the thing, but part of what is asked is missing from the blocks.
- versions: blocks about the same thing disagree, as different times or revisions of it.
- candidates: two or more different things each fit the question's description, with
  different answers, and nothing in the question tells them apart.
- insufficient: no block is about the thing. Blocks about similar but different things do not
  count.

In `blocks`, list the numbers of the blocks about the thing; for candidates, the blocks of every
candidate. In `note`, say what is missing, what differs, or which candidates there are.
"""

S2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "blocks": {"type": "array", "items": {"type": "integer"}},
        "note": {"type": "string"},
    },
    "required": ["verdict", "blocks", "note"],
    "additionalProperties": False,
}

VERSIONS_RULES = """\
- Several blocks describe the same thing at different times and disagree. Answer with what the
  newest of them says, judged by the dates shown in their titles, and add one sentence on what
  the older ones said and when.
"""

CANDIDATES_RULES = """\
- Several different things fit the question's description, and their answers differ. Do not
  pick one. For each, give its name, its answer and its citation, and say which detail of the
  question it fits or does not. End by saying that the blocks do not settle which one is meant.
"""


class S2Row(CallRow):
    verdict: str = ""
    blocks: list[int] = []
    note: str = ""


def meta_line(header: str) -> str:
    """Source, author and dates from a document's metadata header."""
    fields = dict(part.split(": ", 1) for part in header.split(" | ") if ": " in part)
    return " | ".join(f"{k}: {fields[k]}" for k in META_FIELDS if k in fields)


def dated(chunks: Sequence[ContextChunk], heads: Mapping[str, str]) -> list[ContextChunk]:
    """The same chunks with source, author and dates after the title."""
    out = []
    for c in chunks:
        meta = meta_line(heads.get(c.doc_id, ""))
        out.append(c.model_copy(update={"title": f"{c.title} ({meta})" if meta else c.title}))
    return out


def s2_request(
    question: str, chunks: Sequence[ContextChunk], heads: Mapping[str, str], model: str, effort: str
) -> dict[str, Any]:
    blocks = "\n\n".join(
        f'<block number="{n}">\nTitle: {c.title}\n\n{c.text}\n</block>'
        for n, c in enumerate(dated(chunks, heads), start=1)
    )
    return schema_request(model, effort, S2_PROMPT, S2_SCHEMA, f"{blocks}\n\nQuestion: {question}")


def expand(
    chunks: Sequence[ContextChunk],
    matched: Sequence[int],
    by_doc: Mapping[str, Sequence[Chunk]],
    extra_tokens: int = EXTRA_TOKENS,
) -> list[ContextChunk]:
    """The context plus the unseen chunks of the matched blocks' documents, in document order,
    up to extra_tokens more. Only chunks of documents already shown are added."""
    shown = {c.chunk_id for c in chunks}
    docs = list(dict.fromkeys(chunks[n - 1].doc_id for n in matched if 1 <= n <= len(chunks)))
    added: list[ContextChunk] = []
    for doc in docs:
        for c in by_doc.get(doc, ()):
            if c.chunk_id in shown or c.tokens > extra_tokens:
                continue
            added.append(ContextChunk(chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title,
                                      text=c.text))  # fmt: skip
            extra_tokens -= c.tokens
    return [*chunks, *added]


def _with_rules(name: str, rules: str) -> Style:
    def build(question: str, chunks: Sequence[ContextChunk], settings: Answering) -> dict[str, Any]:
        request = build_request(question, chunks, settings)
        request["system"] = SYSTEM_PROMPT + rules
        return request

    return Style(name, build, parse_reply)


PLAIN = Style("markers", build_request, parse_reply)
VERSIONS = _with_rules("versions", VERSIONS_RULES)
CANDIDATES = _with_rules("candidates", CANDIDATES_RULES)


class Route(BaseModel):
    """What the route needs to answer one question: its context and how to ask."""

    route: str
    chunks: list[ContextChunk] = []
    style: str = ""  # "plain", "versions" or "candidates"; empty when no new answer is needed


def plan(
    answer: Answer, row: S2Row | None, by_doc: Mapping[str, Sequence[Chunk]],
    heads: Mapping[str, str],
) -> Route:  # fmt: skip
    if row is None or row.error:
        return Route(route="unchecked")
    if row.verdict == "partial" and row.blocks:
        return Route(route="partial", chunks=expand(answer.context, row.blocks, by_doc),
                     style="plain")  # fmt: skip
    if row.verdict == "versions":
        return Route(route="versions", chunks=dated(answer.context, heads), style="versions")
    if row.verdict == "candidates":
        return Route(route="candidates", chunks=answer.context, style="candidates")
    return Route(route=row.verdict or "unchecked")


def abstain(answer: Answer, note: str) -> Answer:
    return answer.model_copy(update={"sentences": [], "abstained": True,
                                     "raw": f"insufficient context. {note}"})  # fmt: skip


def switched(route: Route, routes: Sequence[str]) -> Route:
    """A route that is not switched on keeps the plain answer."""
    if route.route in ROUTES and route.route not in routes:
        return Route(route=f"{route.route} (off)")
    return route


class Routed(BaseModel):
    """One routed question: the route taken and the new answer, if the route wrote one."""

    question_id: str
    route: str
    answer: Answer | None = None
    failure: Failure | None = None


def s2_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.s2.jsonl")


def routed_calls_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.routed-calls.jsonl")


def corpus_of(answers_path: Path) -> tuple[str, dict[str, str]]:
    """Chunk set and headers of a run; `retrieve run --corpus full` runs are named full-* (E37)."""
    if answers_path.name.startswith("full-"):
        from enterprise_qa.full_corpus import FULL, full_headers

        return FULL, full_headers()
    return CHUNKS, headers()


def check_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    questions = {q.question_id: q.question for q in load_questions()}
    _, heads = corpus_of(answers_path)

    def build(answer: Answer, model: str, effort: str) -> dict[str, Any]:
        return s2_request(questions[answer.question_id], answer.context, heads, model, effort)

    def read(reply: str, answer: Answer) -> dict[str, Any]:
        data = json.loads(reply)
        if data["verdict"] not in VERDICTS:
            raise ValueError(f"unknown verdict {data['verdict']}")
        return {"verdict": data["verdict"], "blocks": data["blocks"], "note": data["note"]}

    return call_all("s2", answers_path, s2_path(answers_path), S2Row, build, read, workers,
                    dry_run, abstentions=True)  # fmt: skip


def answer_all(
    answers_path: Path, workers: int, dry_run: bool, routes: Sequence[str] = ADOPTED
) -> Path:
    """Write ANSWERS-routed.jsonl: the plain answer, an abstention or the route's new answer."""
    config = load_config()
    settings, price = config.answering, config.prices[config.answering.model]
    answers = read_jsonl(answers_path, Answer)
    rows = read_rows(s2_path(answers_path), S2Row)
    questions = {q.question_id: q for q in load_questions()}
    chunk_set, heads = corpus_of(answers_path)
    wanted = {doc for a in answers.values() for c in a.context for doc in [c.doc_id]}
    by_doc: dict[str, list[Chunk]] = {}
    for c in load_chunks(chunk_set):
        if c.doc_id in wanted:
            by_doc.setdefault(c.doc_id, []).append(c)
    for doc in by_doc.values():
        doc.sort(key=lambda c: int(c.chunk_id.rsplit("#", 1)[1]))
    plans = {q: switched(plan(a, rows.get(q), by_doc, heads), routes) for q, a in answers.items()}
    styles = {"plain": PLAIN, "versions": VERSIONS, "candidates": CANDIDATES}

    calls_path = routed_calls_path(answers_path)
    done = {r.question_id: r for r in _read_routed(calls_path) if r.answer}
    todo = [q for q, p in plans.items() if p.style and q not in done]
    if dry_run:
        worst = sum(worst_case_usd(styles[plans[q].style].build(questions[q].question,
                    plans[q].chunks, settings), price) for q in todo)  # fmt: skip
        counts: dict[str, int] = {}
        for p in plans.values():
            counts[p.route] = counts.get(p.route, 0) + 1
        print(f"routes {counts}; {len(todo)} new answers to write, worst case ${worst:.2f}")
        return calls_path
    client = connect()
    budget = Budget(Ledger(config.spend.ledger, config.spend.caps_usd), settings.model, price,
                    run=f"routed {answers_path.stem}")  # fmt: skip
    lock = threading.Lock()

    def work(qid: str) -> None:
        p = plans[qid]
        result = answer_question(client, questions[qid], p.chunks, settings, budget,
                                 styles[p.style])  # fmt: skip
        row = Routed(question_id=qid, route=p.route,
                     answer=result if isinstance(result, Answer) else None,
                     failure=result if isinstance(result, Failure) else None)  # fmt: skip
        with lock, calls_path.open("a") as f:
            f.write(row.model_dump_json() + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))

    done = {r.question_id: r for r in _read_routed(calls_path) if r.answer}
    out_rows, taken = [], {}
    for qid, answer in answers.items():
        p = plans[qid]
        taken[qid] = p.route
        if p.route == "insufficient":
            answer = abstain(answer, rows[qid].note)
        elif p.style and qid in done:
            answer = done[qid].answer  # type: ignore[assignment]
        out_rows.append(answer)
    suffix = "routed" if set(routes) == set(ROUTES) else "-".join(sorted(routes))
    out = answers_path.with_name(f"{answers_path.stem}-{suffix}.jsonl")
    out.write_text("".join(a.model_dump_json() + "\n" for a in out_rows))
    out.with_suffix(".routes.json").write_text(json.dumps(taken, indent=1) + "\n")
    failed = sum(1 for q, p in plans.items() if p.style and q not in done)
    print(f"wrote {out}; {failed} routed answers failed and kept the plain answer")
    return out


def _read_routed(path: Path) -> list[Routed]:
    if not path.exists():
        return []
    return [Routed.model_validate_json(line) for line in path.read_text().split("\n") if line]


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="Sufficiency check before the answer, and routes")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("check", "answer"):
        c = commands.add_parser(name)
        c.add_argument("answers", type=Path)
        c.add_argument("--workers", type=int, default=6)
        c.add_argument("--dry-run", action="store_true")
        if name == "answer":
            c.add_argument(
                "--routes",
                nargs="+",
                choices=ROUTES,
                default=list(ADOPTED),
                help="routes switched on; the rest keep the plain answer (D29)",
            )
    args = cli.parse_args(argv)
    if args.command == "check":
        check_all(args.answers, args.workers, args.dry_run)
    else:
        answer_all(args.answers, args.workers, args.dry_run, args.routes)


if __name__ == "__main__":
    main()
