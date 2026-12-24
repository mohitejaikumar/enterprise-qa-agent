"""Context precision at the chunk level: how many of the chunks we showed were relevant, and
how high the first relevant one ranked.

The retrieval metrics count a document as found when any of its chunks is ranked. That hides
an answer cut off by the context budget: the gold document is shown, but not the chunk with the
answer (E27 follow-up). The benchmark labels documents, not chunks, so chunk labels come from a
judge: it reads the question, the gold answer and its facts, and the chunks of the context in a
hashed order, and marks each chunk relevant or not.

Per question, over the chunks shown, best first:
- precision@k: relevant chunks in the first k, over min(k, chunks shown).
- context precision: the mean of precision@i over the ranks i of the relevant chunks (RAGAS);
  0 when none is relevant.
- MRR: 1 / rank of the first relevant chunk.
The same are given with the document view, where a chunk counts when its document is gold,
and with a free word-overlap check, to show how far each agrees with the judge.

    uv run python -m enterprise_qa.context_precision run CONTEXTS --model M [--limit N] [--dry-run]
    uv run python -m enterprise_qa.context_precision report CONTEXTS --model M [--limit N]
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import openai
from pydantic import BaseModel

from enterprise_qa import judge_prompts as prompts
from enterprise_qa.chunk_eval import content_words
from enterprise_qa.config import load_config
from enterprise_qa.context_recall import Context, information_facts, load_contexts
from enterprise_qa.data import iter_documents, load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.judge import (
    Batches,
    Cache,
    Call,
    JudgeError,
    RelevanceOutput,
    format_dry_run,
    make_calls,
    ratio_estimate,
    request,
    single_process,
    unpaid,
)
from enterprise_qa.schemas import Question, QuestionType
from enterprise_qa.spend import Ledger

KS = (1, 5, 10)
OVERLAP = 0.6  # share of a fact's words, among those the gold documents have, for the word check


class ChunkResult(BaseModel):
    question_id: str
    question_type: QuestionType
    judge: str
    has_gold: bool  # the question has gold documents, so the other two views apply
    relevant: list[bool] = []  # by the judge, in rank order
    gold_doc: list[bool] = []  # the chunk's document is gold
    overlap: list[bool] = []  # gold document and words of a fact
    reasons: list[str] = []
    error: str | None = None


def _order(context: Context) -> list[int]:
    """Indices of the chunks in a hashed order, so the judge cannot see the ranks."""
    return sorted(
        range(len(context.context)),
        key=lambda i: hashlib.sha256(context.context[i].text.encode()).hexdigest(),
    )


def build_call(context: Context, question: Question, model: str) -> Call:
    chunks = context.context
    passages = [
        {"id": f"P{n}", "title": chunks[i].title, "text": chunks[i].text}
        for n, i in enumerate(_order(context), start=1)
    ]
    data = {
        "question": question.question,
        "reference_answer": question.gold_answer,
        "facts": information_facts(question),
        "passages": passages,
    }
    prompt = prompts.RELEVANCE.format(data=json.dumps(data, ensure_ascii=False))
    return request(model, "relevance", prompt, tuple(p["id"] for p in passages))


def fact_overlap(text: str, facts: Sequence[str], gold_text: str) -> bool:
    """Some fact has at least OVERLAP of its words, among those the gold documents have, here."""
    available, here = content_words(gold_text), content_words(text)
    for fact in facts:
        wanted = content_words(fact) & available
        if wanted and len(wanted & here) / len(wanted) >= OVERLAP:
            return True
    return False


def score(
    context: Context, question: Question, model: str, cache: Cache, gold_text: str
) -> ChunkResult:
    gold = set(question.gold_doc_ids)
    facts = information_facts(question)
    result = ChunkResult(
        question_id=question.question_id, question_type=question.question_type, judge=model,
        has_gold=bool(gold),
        gold_doc=[c.doc_id in gold for c in context.context],
        overlap=[c.doc_id in gold and fact_overlap(c.text, facts, gold_text)
                 for c in context.context],
    )  # fmt: skip
    try:
        output = cache.verdict(build_call(context, question, model))
    except JudgeError as e:
        result.error = str(e)
        return result
    assert isinstance(output, RelevanceOutput)
    verdicts = {item.id: item for item in output.passages}
    by_rank: dict[int, tuple[bool, str]] = {}
    for n, i in enumerate(_order(context), start=1):
        item = verdicts[f"P{n}"]
        by_rank[i] = (item.verdict == "relevant", item.reason)
    result.relevant = [by_rank[i][0] for i in range(len(context.context))]
    result.reasons = [by_rank[i][1] for i in range(len(context.context))]
    return result


# --- Metrics ---


def precision_at(labels: Sequence[bool], k: int) -> float:
    shown = labels[:k]
    return sum(shown) / len(shown) if shown else 0.0


def average_precision(labels: Sequence[bool]) -> float:
    """RAGAS context precision: mean of precision@i over the ranks i of relevant chunks."""
    ranks = [i for i, rel in enumerate(labels, start=1) if rel]
    return sum(precision_at(labels, i) for i in ranks) / len(ranks) if ranks else 0.0


def reciprocal_rank(labels: Sequence[bool]) -> float:
    return next((1 / i for i, rel in enumerate(labels, start=1) if rel), 0.0)


def metrics(labels: Sequence[bool]) -> dict[str, float]:
    out = {f"precision@{k}": precision_at(labels, k) for k in KS}
    out["context precision"] = average_precision(labels)
    out["MRR"] = reciprocal_rank(labels)
    out["any relevant"] = float(any(labels))
    return out


VIEWS = {"judge (chunk)": "relevant", "gold document": "gold_doc", "word overlap": "overlap"}


def _cell(rows: Sequence[float]) -> str:
    e = ratio_estimate([(r, 1) for r in rows])
    return f"{e.mean:.3f} ({e.low:.2f} to {e.high:.2f})" if e else "n/a"


def format_report(results: Sequence[ChunkResult]) -> str:
    scored = [r for r in results if not r.error]
    labelled = [r for r in scored if r.has_gold]
    names = list(metrics([True]))
    lines = [f"| view | n | {' | '.join(names)} |", "| --- " * (len(names) + 2) + "|"]
    for view, field in VIEWS.items():
        group = scored if field == "relevant" else labelled
        per = [metrics(getattr(r, field)) for r in group]
        cells = " | ".join(_cell([p[name] for p in per]) for name in names)
        lines.append(f"| {view} | {len(group)} | {cells} |")

    by_type: dict[str, list[ChunkResult]] = {}
    for r in sorted(scored, key=lambda r: r.question_type):
        by_type.setdefault(r.question_type, []).append(r)
    lines += ["", "| question type | n | judge context precision | gold-document context "
              "precision | judge precision@5 | gold-document precision@5 |",
              "| --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for name, group in by_type.items():
        j = [metrics(r.relevant) for r in group]
        d = [metrics(r.gold_doc) for r in group]
        lines.append(
            f"| {name} | {len(group)} | {_mean(j, 'context precision')} | "
            f"{_mean(d, 'context precision')} | {_mean(j, 'precision@5')} | "
            f"{_mean(d, 'precision@5')} |"
        )

    pairs = [
        (rel, other) for r in scored for rel, other in zip(r.relevant, r.gold_doc, strict=True)
    ]
    lines += ["", "| chunks | judge relevant | judge not relevant |", "| --- | --- | --- |"]
    for name, view in (("gold document", True), ("other document", False)):
        rel = sum(1 for a, b in pairs if a and b == view)
        lines.append(f"| {name} | {rel} | {sum(1 for _, b in pairs if b == view) - rel} |")
    agree = _agreement(scored)
    lines += [
        "",
        f"Word overlap agrees with the judge on {agree:.1%} of chunks.",
        f"Questions with a gold-document chunk shown but no relevant chunk: "
        f"{sum(any(r.gold_doc) and not any(r.relevant) for r in scored)}.",
        f"Failed or missing calls: {len(results) - len(scored)}",
    ]
    return "\n".join(lines)


def _mean(rows: Sequence[Mapping[str, float]], name: str) -> str:
    return f"{sum(r[name] for r in rows) / len(rows):.3f}" if rows else "n/a"


def _agreement(results: Sequence[ChunkResult]) -> float:
    pairs = [(a, b) for r in results for a, b in zip(r.relevant, r.overlap, strict=True)]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else 0.0


def examples(
    results: Sequence[ChunkResult], contexts: Mapping[str, Context],
    questions: Mapping[str, Question], n: int = 5,
) -> str:  # fmt: skip
    """Chunks where the document view and the judge disagree, in both directions."""
    found: list[str] = []
    for want_gold in (True, False, True, False, True):
        for r in sorted(results, key=lambda r: r.question_id):
            if r.error or any(r.question_id in f for f in found):
                continue
            hit = next((i for i, (rel, gold) in enumerate(zip(r.relevant, r.gold_doc,
                       strict=True)) if gold == want_gold and rel != want_gold), None)  # fmt: skip
            if hit is not None:
                c = contexts[r.question_id].context[hit]
                kind = "gold document, judged not relevant" if want_gold else (
                    "other document, judged relevant")  # fmt: skip
                found.append(
                    f"- **{r.question_id}** rank {hit + 1} `{c.chunk_id}` ({kind}): "
                    f"{' '.join(questions[r.question_id].question.split())[:160]}\n"
                    f"  - judge: {r.reasons[hit]}"
                )
                break
        if len(found) >= n:
            break
    return "\n".join(found)


# --- Command line ---


def evaluate(args: argparse.Namespace, cache: Cache, ledger: Ledger) -> None:
    ids = set(load_split()[args.split])
    questions = {
        q.question_id: q for q in load_questions() if q.question_id in ids and information_facts(q)
    }
    contexts = {i: c for i, c in load_contexts(args.contexts, None).items() if i in questions}
    if args.limit:
        kept = sorted(contexts, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        contexts = {i: contexts[i] for i in kept[: args.limit]}
    if not contexts:
        raise ValueError(f"no context for any {args.split} question")
    name = f"{args.contexts.stem}-{args.split}"
    calls = [build_call(c, questions[i], args.model) for i, c in contexts.items()]
    if args.command != "report" and args.dry_run:
        pending = Batches(None, cache, ledger).pending()
        print(format_dry_run(calls, unpaid(calls, cache, pending), ledger))
        return
    if args.command != "report":
        with single_process(cache.directory):
            make_calls(calls, cache, ledger, batch=False, run=f"context precision {name}")

    wanted = {d for i in contexts for d in questions[i].gold_doc_ids}
    texts: dict[str, list[str]] = {}
    for doc in iter_documents():
        if doc.doc_id in wanted:
            texts.setdefault(doc.doc_id, []).append(doc.content)
    results = [
        score(c, questions[i], args.model, cache,
              "\n".join(t for d in questions[i].gold_doc_ids for t in texts.get(d, [])))
        for i, c in contexts.items()
    ]  # fmt: skip
    path = cache.directory / f"precision-{name}-{args.model}.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in results))
    print(f"### chunk-level context precision, {name}, judged by {args.model}\n")
    print(format_report(results))
    if args.split == "dev":
        print(f"\n#### Examples\n\n{examples(results, contexts, questions) or 'none'}")
    print(f"\nwrote {path}")


def main(argv: Sequence[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(prog="context_precision", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("contexts", type=Path, help="JSONL file of contexts, such as answers")
    parser.add_argument("--model", choices=config.judging.candidates, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, metavar="N", help="a fixed sample of N questions")
    parser.add_argument("--dry-run", action="store_true", help="show the cost and stop")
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
