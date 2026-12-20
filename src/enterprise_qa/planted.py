"""Check whether the judge catches wrong citations, with errors that we planted ourselves.

Human labels hold almost no wrong citations, so agreement with them cannot show that a judge
would notice one. Here the right verdict is known because we made the error: one sentence of a
real dev answer gets a changed number, name or condition, or is cited to another document that
was retrieved for the same question. Untouched citations are mixed in as controls, because a
judge that rejects everything would also catch every error.

`draft` picks the sentences. The changed wording is then written by hand into the file, and every
item is checked by a reader who does not know its kind.

    uv run python -m enterprise_qa.planted draft  ANSWERS --exclude FILE [FILE ...] --out PLANTS
    uv run python -m enterprise_qa.planted run    ANSWERS PLANTS --model M [--dry-run]
    uv run python -m enterprise_qa.planted report ANSWERS PLANTS --model M
"""

import argparse
import random
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, get_args

import openai
from pydantic import BaseModel

from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.judge import (
    Agreement,
    Batches,
    Cache,
    Call,
    CitationsOutput,
    JudgeError,
    build_calls,
    format_dry_run,
    load_answers,
    make_calls,
    single_process,
    unpaid,
)
from enterprise_qa.schemas import Answer, Citation, Question
from enterprise_qa.spend import Ledger

Kind = Literal["control", "number", "name", "condition", "wrong_document"]
KINDS: tuple[Kind, ...] = get_args(Kind)
MAX_DOCUMENT_CHARS = 15_000  # keeps the items readable and the calls cheap
MIN_SENTENCE_CHARS = 50
ABOUT_THE_CONTEXT = re.compile(
    r"\b(blocks?|documents?|sources?|context|notes?|do(es)?n't|do(es)? not|no)\b", re.IGNORECASE
)


class Plant(BaseModel):
    """One sentence with one citation, and whether the citation is right."""

    id: str
    kind: Kind
    question_id: str
    sentence: int  # position in the answer, from 1
    chunk_id: str  # the document cited in the test
    original: str
    text: str = ""  # the sentence shown to the judge; empty until an edit is written
    note: str = ""  # what was changed, and what the document says

    @property
    def right(self) -> bool:
        return self.kind == "control"


def draft(answers: Sequence[Answer], per_kind: int, seed: int) -> list[Plant]:
    """Pick at most one sentence per answer, and spread the kinds over them at random."""
    rng = random.Random(seed)
    shuffled = sorted(answers, key=lambda a: a.question_id)
    rng.shuffle(shuffled)
    quota = dict.fromkeys(KINDS, per_kind)
    plants: list[Plant] = []
    for answer in shuffled:
        chunks = {c.chunk_id: c for c in answer.context if len(c.text) <= MAX_DOCUMENT_CHARS}
        options = [
            (i, s)
            for i, s in enumerate(answer.sentences, start=1)
            if len(s.citations) == 1
            and s.citations[0].chunk_id in chunks
            and len(s.text) >= MIN_SENTENCE_CHARS
            and not ABOUT_THE_CONTEXT.search(s.text)
        ]
        kinds = [k for k in KINDS if quota[k]]
        if not options or not kinds:
            continue
        kind = max(kinds, key=lambda k: (quota[k], rng.random()))
        if kind == "number":
            options = [o for o in options if re.search(r"\d", o[1].text)]
        if not options:
            continue
        position, sentence = rng.choice(options)
        cited = sentence.citations[0].chunk_id
        others = sorted(c for c in chunks if c != cited)
        if kind == "wrong_document" and not others:
            continue
        quota[kind] -= 1
        plants.append(
            Plant(
                id=f"P{len(plants) + 1:02}", kind=kind, question_id=answer.question_id,
                sentence=position, original=sentence.text,
                chunk_id=rng.choice(others) if kind == "wrong_document" else cited,
                text=sentence.text if kind in ("control", "wrong_document") else "",
            )
        )  # fmt: skip
    return plants


def build_call(plant: Plant, answer: Answer, question: Question, model: str) -> Call:
    """The judge's normal citation call, on the planted citation alone."""
    if not plant.text or (plant.text == plant.original) != (
        plant.kind in ("control", "wrong_document")
    ):
        raise ValueError(f"{plant.id}: the wording does not fit the kind {plant.kind}")
    if answer.sentences[plant.sentence - 1].text != plant.original:
        raise ValueError(f"{plant.id}: the plant belongs to another answer")
    sentences = [s.model_copy(update={"citations": []}) for s in answer.sentences]
    sentences[plant.sentence - 1].text = plant.text
    sentences[plant.sentence - 1].citations = [Citation(chunk_id=plant.chunk_id)]
    changed = answer.model_copy(update={"sentences": sentences})
    return build_calls(changed, question, model, official=False)["citations"]


class Result(BaseModel):
    plant: Plant
    verdict: str | None  # None after an error
    reason: str

    @property
    def accepted(self) -> bool:
        """Whether citation precision would count this citation as good."""
        return self.verdict in ("full", "partial")


def score(plant: Plant, call: Call, cache: Cache) -> Result:
    try:
        output = cache.verdict(call)
    except JudgeError as e:
        return Result(plant=plant, verdict=None, reason=str(e))
    assert isinstance(output, CitationsOutput)
    return Result(plant=plant, verdict=output.pairs[0].verdict, reason=output.pairs[0].reason)


def format_report(results: Sequence[Result]) -> str:
    """Right verdicts by kind. For recall, a wrong citation must also not count as full support."""
    lines = [
        "| kind | items | judged right | 95% interval | full | partial | none | contradicts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def row(name: str, group: Sequence[Result]) -> str:
        right = sum(r.accepted == r.plant.right for r in group)
        low, high = Agreement(
            both_yes=right, false_accepts=len(group) - right, false_rejects=0, both_no=0
        ).wilson
        counts = [
            str(sum(r.verdict == v for r in group))
            for v in ("full", "partial", "none", "contradicts")
        ]
        share = f"{right} ({right / len(group):.0%}) | {low:.0%} to {high:.0%}"
        return f"| {name} | {len(group)} | {share} | {' | '.join(counts)} |"

    judged = [r for r in results if r.verdict]
    for kind in KINDS:
        if group := [r for r in judged if r.plant.kind == kind]:
            lines.append(row(kind, group))
    if planted := [r for r in judged if not r.plant.right]:
        lines.append(row("**all planted errors**", planted))
    lines.append(f"\nFailed or missing calls: {len(results) - len(judged)}")
    for r in judged:
        if r.accepted != r.plant.right:
            p = r.plant
            lines.append(f'- **{p.id}** ({p.kind}) judged {r.verdict}: "{p.text}"')
            lines.append(f"  - Planted: {p.note or 'nothing, or another document'}")
            lines.append(f"  - Judge: {r.reason}")
    return "\n".join(lines)


def load_plants(path: Path) -> list[Plant]:
    return [Plant.model_validate_json(x) for x in path.read_text().split("\n") if x.strip()]


def evaluate(args: argparse.Namespace, cache: Cache, ledger: Ledger) -> None:
    answers: Mapping[str, Answer] = {a.question_id: a for a in load_answers(args.answers, "dev")}
    if args.command == "draft":
        if args.out.exists():
            raise ValueError(f"{args.out} exists, and may hold written edits")
        used = set(re.findall(r"qst_\d+", "".join(p.read_text() for p in args.exclude)))
        free = [a for i, a in answers.items() if i not in used]
        plants = draft(free, args.per_kind, load_config().split.seed)
        args.out.write_text("".join(p.model_dump_json() + "\n" for p in plants))
        print(f"wrote {len(plants)} items to {args.out}")
        return

    questions = {q.question_id: q for q in load_questions()}
    plants = load_plants(args.plants)
    calls = [
        build_call(p, answers[p.question_id], questions[p.question_id], args.model) for p in plants
    ]
    if args.command == "run" and args.dry_run:
        pending = Batches(None, cache, ledger).pending()
        print(format_dry_run(calls, unpaid(calls, cache, pending), ledger))
        return
    if args.command == "run":
        with single_process(cache.directory):
            make_calls(calls, cache, ledger, batch=False, run=f"planted {args.plants.stem}")
    print(f"### planted citation errors, judged by {args.model}\n")
    print(format_report([score(p, c, cache) for p, c in zip(plants, calls, strict=True)]))


def main(argv: Sequence[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(prog="planted", description="Test the judge on known errors")
    commands = parser.add_subparsers(dest="command", required=True)
    drafting = commands.add_parser("draft", help="pick sentences to plant errors in")
    drafting.add_argument("answers", type=Path, help="JSONL file of answers")
    drafting.add_argument(
        "--exclude", type=Path, nargs="+", default=[], help="question ids to skip"
    )
    drafting.add_argument("--per-kind", type=int, default=14)
    drafting.add_argument("--out", type=Path, required=True)
    for name, help_ in (("run", "judge the items"), ("report", "score the verdicts collected")):
        command = commands.add_parser(name, help=help_)
        command.add_argument("answers", type=Path, help="JSONL file of answers")
        command.add_argument("plants", type=Path, help="JSONL file of planted items")
        command.add_argument("--model", choices=config.judging.candidates, required=True)
        if name == "run":
            command.add_argument("--dry-run", action="store_true", help="show the cost and stop")
    args = parser.parse_args(argv)

    cache = Cache(config.paths.cache / "judgements")
    ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
    try:
        evaluate(args, cache, ledger)
    except openai.OpenAIError as error:  # its message can contain part of the API key
        sys.exit(f"error: {type(error).__name__} {getattr(error, 'status_code', '')}")
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
