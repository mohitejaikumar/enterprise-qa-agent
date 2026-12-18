"""Context recall: did the text we retrieved hold the facts needed for the answer?

Document recall says whether the right document was found. This says whether the right part of
it was shown, so it can compare ways of cutting documents into chunks. An LLM judge reads the
top k chunks of a question and marks each answer fact as found or missing.

- context recall of a question: facts found / facts that state information.
- Facts that only forbid something ("The answer must not claim ...") or apply on a condition
  ("If the answer mentions ...") are left out, because no document has to contain them.
- Unanswerable questions are left out: their only fact is a rule about admitting the gap.
- A failed judge call is an error: counted, and left out of the average.

Two controls check the judge itself: whole gold documents as context should score near 1, and
the context of another question near 0.

    uv run python -m enterprise_qa.context_recall run    CONTEXTS --model M [--k N] [--dry-run]
    uv run python -m enterprise_qa.context_recall submit CONTEXTS --model M [--k N] [--dry-run]
    uv run python -m enterprise_qa.judge collect
    uv run python -m enterprise_qa.context_recall report CONTEXTS --model M [--k N]

CONTEXTS is a JSONL file with a question_id and its context chunks, best first, per line.
An answer file is one. Add --control gold or --control shuffled for the controls.
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import openai
from pydantic import BaseModel

from enterprise_qa import judge_prompts as prompts
from enterprise_qa.config import load_config
from enterprise_qa.data import iter_documents, load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.judge import (
    UNANSWERABLE,
    Batches,
    Cache,
    Call,
    ContextOutput,
    JudgeError,
    format_dry_run,
    make_calls,
    ratio_estimate,
    request,
    single_process,
    unpaid,
)  # fmt: skip
from enterprise_qa.retrieval_metrics import Estimate
from enterprise_qa.schemas import ContextChunk, Question, QuestionType
from enterprise_qa.spend import Ledger

# Facts about what the answer must avoid, or may or must do only in some case.
NOT_INFORMATION = re.compile(
    r"^(the|an?) (\w+ )?answer (must not|should not|cannot|may)\b|^if\b.*\banswer\b", re.I
)


class Context(BaseModel):
    """The chunks retrieved for one question, best first."""

    question_id: str
    context: list[ContextChunk]


class FactResult(BaseModel):
    fact: str
    found: bool
    reason: str


class ContextResult(BaseModel):
    question_id: str
    question_type: QuestionType
    judge: str
    document_recall: float | None  # None when the question has no gold documents
    facts: list[FactResult] = []
    error: str | None = None

    @property
    def recall(self) -> float:
        return sum(f.found for f in self.facts) / len(self.facts)


def information_facts(question: Question) -> list[str]:
    """The answer facts that a document could state."""
    if question.question_type == UNANSWERABLE:
        return []
    return [f for f in question.answer_facts if not NOT_INFORMATION.search(f)]


def build_call(context: Context, question: Question, model: str) -> Call:
    # Order by content, so the judge cannot see the ranks.
    chunks = sorted(context.context, key=lambda c: hashlib.sha256(c.text.encode()).hexdigest())
    facts = [{"id": f"F{i}", "fact": f} for i, f in enumerate(information_facts(question), 1)]
    data = {
        "question": question.question,
        "passages": [{"title": c.title, "text": c.text} for c in chunks],
        "facts": facts,
    }
    prompt = prompts.CONTEXT.format(data=json.dumps(data, ensure_ascii=False))
    return request(model, "context", prompt, tuple(f["id"] for f in facts))


def score(context: Context, question: Question, model: str, cache: Cache) -> ContextResult:
    gold = set(question.gold_doc_ids)
    shown = {c.doc_id for c in context.context}
    result = ContextResult(
        question_id=question.question_id, question_type=question.question_type, judge=model,
        document_recall=len(gold & shown) / len(gold) if gold else None,
    )  # fmt: skip
    try:
        output = cache.verdict(build_call(context, question, model))
    except JudgeError as e:
        result.error = str(e)
        return result
    assert isinstance(output, ContextOutput)
    verdicts = {item.id: item for item in output.facts}
    for i, fact in enumerate(information_facts(question), 1):
        item = verdicts[f"F{i}"]
        result.facts.append(
            FactResult(fact=fact, found=item.verdict == "found", reason=item.reason)
        )
    return result


# --- Report ---


def _cell(estimate: Estimate | None) -> str:
    return f"{estimate.mean:.3f} ({estimate.low:.3f} to {estimate.high:.3f})" if estimate else "n/a"


def format_report(results: Sequence[ContextResult]) -> str:
    scored = [r for r in results if not r.error]
    by_type: dict[str, list[ContextResult]] = {"all": scored}
    for r in sorted(scored, key=lambda r: r.question_type):
        by_type.setdefault(r.question_type, []).append(r)
    lines = [
        "| question type | n | facts | context recall | document recall |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, group in by_type.items():
        facts = ratio_estimate([(r.recall, 1) for r in group])
        documents = ratio_estimate(
            [(r.document_recall, 1) for r in group if r.document_recall is not None]
        )
        n_facts = sum(len(r.facts) for r in group)
        lines.append(f"| {name} | {len(group)} | {n_facts} | {_cell(facts)} | {_cell(documents)} |")
    labelled = [r for r in scored if r.document_recall is not None]
    lines += [
        "",
        "| questions | every fact found | some missing | none found |",
        "| --- | --- | --- | --- |",
    ]
    for name, group in (
        ("every gold document shown", [r for r in labelled if r.document_recall == 1]),
        ("some gold documents shown", [r for r in labelled if 0 < (r.document_recall or 0) < 1]),
        ("no gold document shown", [r for r in labelled if r.document_recall == 0]),
    ):
        whole, none = sum(r.recall == 1 for r in group), sum(r.recall == 0 for r in group)
        lines.append(f"| {name} | {whole} | {len(group) - whole - none} | {none} |")
    lines += ["", f"Failed or missing calls: {len(results) - len(scored)}"]
    return "\n".join(lines)


def examples(
    results: Sequence[ContextResult], questions: Mapping[str, Question], n: int = 5
) -> str:
    """Questions where the two recalls disagree most, then the lowest context recall."""

    def gap(r: ContextResult) -> float:
        return abs(r.recall - (r.document_recall if r.document_recall is not None else r.recall))

    worst = sorted(
        (r for r in results if not r.error and (r.recall < 1 or gap(r))),
        key=lambda r: (-gap(r), r.recall, r.question_id),
    )
    lines = []
    for r in worst[:n]:
        shown = "n/a" if r.document_recall is None else f"{r.document_recall:.2f}"
        wanted = next((f for f in r.facts if not f.found), r.facts[0])
        lines.append(
            f"- **{r.question_id}** ({r.question_type}), context recall {r.recall:.2f}, document "
            f"recall {shown}: {' '.join(questions[r.question_id].question.split())}\n"
            f"  - {'found' if wanted.found else 'missing'}: {wanted.fact} ({wanted.reason})"
        )
    return "\n".join(lines)


# --- Contexts ---


def load_contexts(path: Path, k: int | None) -> dict[str, Context]:
    rows: dict[str, Context] = {}
    # Document text can hold characters that splitlines() would also treat as line ends.
    for line in path.read_text().split("\n"):
        if line.strip():
            row = Context.model_validate_json(line)
            if row.question_id in rows:
                raise ValueError(f"{path.name}: question {row.question_id} appears twice")
            if k and len(row.context) < k:
                raise ValueError(f"{path.name}: {row.question_id} has fewer than {k} chunks")
            row.context = row.context[:k]
            rows[row.question_id] = row
    return rows


def gold_contexts(questions: Sequence[Question]) -> dict[str, Context]:
    """Every gold document in full. Questions without gold documents are left out."""
    wanted = {id_ for q in questions for id_ in q.gold_doc_ids}
    chunks = {
        d.doc_id: ContextChunk(chunk_id=d.doc_id, doc_id=d.doc_id, title=d.title, text=d.content)
        for d in iter_documents()
        if d.doc_id in wanted
    }
    return {
        q.question_id: Context(
            question_id=q.question_id, context=[chunks[id_] for id_ in q.gold_doc_ids]
        )
        for q in questions
        if q.gold_doc_ids
    }


def shuffled_contexts(contexts: Mapping[str, Context]) -> dict[str, Context]:
    """Give each question the context of the next one, in a fixed random-looking order."""
    ids = sorted(contexts, key=lambda id_: hashlib.sha256(id_.encode()).hexdigest())
    following = [*ids[1:], *ids[:1]]
    return {
        id_: Context(question_id=id_, context=contexts[other].context)
        for id_, other in zip(ids, following, strict=True)
    }


# --- Command line ---


def evaluate(args: argparse.Namespace, cache: Cache, ledger: Ledger) -> None:
    ids = set(load_split()[args.split])
    questions = {
        q.question_id: q for q in load_questions() if q.question_id in ids and information_facts(q)
    }
    if args.control == "gold":
        contexts = gold_contexts(list(questions.values()))
    else:
        contexts = {i: c for i, c in load_contexts(args.contexts, args.k).items() if i in questions}
        if args.control == "shuffled":
            contexts = shuffled_contexts(contexts)
    if args.limit:
        kept = sorted(contexts, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        contexts = {i: contexts[i] for i in kept[: args.limit]}
    if not contexts:
        raise ValueError(f"no context for any {args.split} question")
    unused = len(questions) - len(contexts)

    name = f"{args.control or args.contexts.stem}-{args.split}-k{args.k or 'all'}"
    calls = [build_call(c, questions[i], args.model) for i, c in contexts.items()]
    if args.command != "report" and args.dry_run:
        pending = Batches(None, cache, ledger).pending()
        print(format_dry_run(calls, unpaid(calls, cache, pending), ledger))
        return
    if args.command != "report":
        with single_process(cache.directory):
            make_calls(
                calls, cache, ledger,
                batch=args.command == "submit", run=f"context recall {name}",
            )  # fmt: skip
    if args.command == "submit":
        print("run `judge collect` later, then `report`")
        return

    results = [score(c, questions[i], args.model, cache) for i, c in contexts.items()]
    path = cache.directory / f"context-{name}-{args.model}.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in results))
    print(f"### context recall, {name}, judged by {args.model}\n")
    print(format_report(results))
    print(f"\n{unused} questions with usable facts have no context here.")
    if args.split == "dev":
        print(f"\n#### Examples\n\n{examples(results, questions) or 'none'}")
    print(f"\nwrote {path}")


def main(argv: Sequence[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(prog="context_recall", description="Score retrieved text")
    parser.add_argument("command", choices=["run", "submit", "report"])
    parser.add_argument("contexts", type=Path, nargs="?", help="JSONL file of contexts")
    parser.add_argument("--model", choices=config.judging.candidates, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--k", type=int, help="use only the first k chunks")
    parser.add_argument("--control", choices=["gold", "shuffled"], help="check the judge instead")
    parser.add_argument("--limit", type=int, metavar="N", help="a fixed sample of N questions")
    parser.add_argument("--dry-run", action="store_true", help="show the cost and stop")
    args = parser.parse_args(argv)
    if (args.contexts is None) != (args.control == "gold"):
        parser.error("give a CONTEXTS file, except with --control gold")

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
