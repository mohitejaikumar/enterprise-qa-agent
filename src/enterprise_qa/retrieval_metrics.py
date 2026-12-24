"""Score retrieval runs against gold documents, with intervals that show sampling noise.

Every metric here is document level. Relevance is binary: a document is gold or it is not, and
a document counts as found when any of its chunks is ranked, even if the chunk with the answer is
not. context_precision.py and context_recall.py measure the chunks themselves.

Questions without gold documents cannot be scored and are only counted. Recall@k stays below 1
for a question with more than k gold documents, and precision@k is low by construction because
most questions have one.

Usage: python -m enterprise_qa.retrieval_metrics RUN.jsonl --split dev [--compare OTHER.jsonl]
"""

import argparse
import json
import math
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel

from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.schemas import Question, QuestionType, Retrieval

DEFAULT_KS = (5, 10)
DEFAULT_RESAMPLES = 2_000
DEFAULT_SEED = 0
TIE_TOLERANCE = 1e-12  # the same nDCG summed in another order can differ in the last bit

SplitName = Literal["dev", "test", "all"]
Run = Mapping[str, Retrieval]  # keyed by question id
Scores = dict[str, float]  # metric name to value, for one question


class Estimate(BaseModel):
    """A mean over questions with its 95% bootstrap interval."""

    mean: float
    low: float
    high: float


class Group(BaseModel):
    n: int
    metrics: dict[str, Estimate]


class Latency(BaseModel):
    n: int
    p50: float
    p95: float
    p99: float


class Report(BaseModel):
    unlabelled: int  # questions left out because they have no gold documents
    fewest_returned: int  # below k, recall@k is limited by the run and not by its ranking
    overall: Group
    by_type: dict[str, Group]
    by_source: dict[str, Group]  # a question with several sources counts in each
    latency: Latency | None


class Difference(Estimate):
    """Run A minus run B, so a positive mean favours run A."""

    improved: int
    worsened: int
    tied: int


class Comparison(BaseModel):
    n: int
    metrics: dict[str, Difference]


class GoldResult(BaseModel):
    doc_id: str
    title: str | None
    rank: int | None  # None when the document was not retrieved at all


class Failure(BaseModel):
    question_id: str
    question_type: QuestionType
    question: str
    k: int
    recall: float
    gold: list[GoldResult]
    retrieved: list[str]  # the top k ids


def load_run(path: Path) -> dict[str, Retrieval]:
    run: dict[str, Retrieval] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        retrieval = Retrieval.model_validate_json(line)
        if retrieval.question_id in run:
            raise ValueError(f"{path.name}: question {retrieval.question_id} appears twice")
        run[retrieval.question_id] = retrieval
    return run


def select_questions(questions: Sequence[Question], split: SplitName, path: Path) -> list[Question]:
    """Keep the questions of one split. "all" means every question and needs no split file."""
    if split == "all":
        return list(questions)
    by_id = {q.question_id: q for q in questions}
    ids = json.loads(path.read_text())[split]
    if unknown := [i for i in ids if i not in by_id]:
        raise ValueError(f"{path.name}: unknown {split} questions {unknown[:5]}")
    return [by_id[i] for i in ids]


def score(doc_ids: Sequence[str], gold_doc_ids: Iterable[str], ks: Sequence[int]) -> Scores:
    """Score one ranked list. The reciprocal rank looks at the whole list, not only the top k."""
    gold = set(gold_doc_ids)
    if not gold:
        raise ValueError("cannot score a question without gold documents")
    if not ks or min(ks) < 1:
        raise ValueError("every k must be at least 1")
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("duplicate document ids in one retrieval")

    ranks = [rank for rank, doc_id in enumerate(doc_ids, start=1) if doc_id in gold]
    scores = {"mrr": 1 / ranks[0] if ranks else 0.0}
    for k in ks:
        hits = [rank for rank in ranks if rank <= k]
        ideal = sum(_discount(rank) for rank in range(1, min(len(gold), k) + 1))
        scores[f"recall@{k}"] = len(hits) / len(gold)
        scores[f"precision@{k}"] = len(hits) / k
        scores[f"ndcg@{k}"] = sum(_discount(rank) for rank in hits) / ideal
    return scores


def score_questions(
    questions: Sequence[Question], run: Run, ks: Sequence[int] = DEFAULT_KS
) -> dict[str, Scores]:
    """Score every labelled question, after checking that the run covers all the questions."""
    if missing := [q.question_id for q in questions if q.question_id not in run]:
        raise ValueError(f"{len(missing)} questions missing from the run, e.g. {missing[:5]}")
    scores: dict[str, Scores] = {}
    for q in questions:
        doc_ids = run[q.question_id].doc_ids
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError(f"question {q.question_id}: duplicate document ids in one retrieval")
        if q.gold_doc_ids:
            scores[q.question_id] = score(doc_ids, q.gold_doc_ids, ks)
    if not scores:
        raise ValueError("no question has gold documents, so there is nothing to score")
    return scores


def evaluate(
    questions: Sequence[Question],
    run: Run,
    ks: Sequence[int] = DEFAULT_KS,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Report:
    """Aggregate a run. Latency covers all the questions given, unlabelled ones included."""
    scores = score_questions(questions, run, ks)
    by_type: dict[str, list[Scores]] = {}
    by_source: dict[str, list[Scores]] = {}
    for q in questions:
        if q.question_id in scores:
            by_type.setdefault(q.question_type, []).append(scores[q.question_id])
            for source in set(q.sources):
                by_source.setdefault(source, []).append(scores[q.question_id])

    def group(rows: list[Scores]) -> Group:
        return Group(n=len(rows), metrics=bootstrap_means(rows, resamples, seed))

    retrievals = [run[q.question_id] for q in questions]
    latencies = [r.latency_ms for r in retrievals if r.latency_ms is not None]
    return Report(
        unlabelled=len(questions) - len(scores),
        fewest_returned=min(len(r.doc_ids) for r in retrievals),
        overall=group(list(scores.values())),
        by_type={name: group(by_type[name]) for name in sorted(by_type)},
        by_source={name: group(by_source[name]) for name in sorted(by_source)},
        latency=Latency(
            n=len(latencies),
            p50=percentile(latencies, 50),
            p95=percentile(latencies, 95),
            p99=percentile(latencies, 99),
        )
        if latencies
        else None,
    )


def compare(
    questions: Sequence[Question],
    run_a: Run,
    run_b: Run,
    ks: Sequence[int] = DEFAULT_KS,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Comparison:
    """Compare two runs question by question, as A minus B.

    Pairing removes the noise of some questions being harder than others, so a real gain shows
    up here even when the two runs' own intervals overlap.
    """
    a, b = score_questions(questions, run_a, ks), score_questions(questions, run_b, ks)
    rows = [{name: a[qid][name] - b[qid][name] for name in a[qid]} for qid in a]
    metrics = {}
    for name, estimate in bootstrap_means(rows, resamples, seed).items():
        improved = sum(row[name] > TIE_TOLERANCE for row in rows)
        worsened = sum(row[name] < -TIE_TOLERANCE for row in rows)
        metrics[name] = Difference(
            **estimate.model_dump(),
            improved=improved,
            worsened=worsened,
            tied=len(rows) - improved - worsened,
        )
    return Comparison(n=len(rows), metrics=metrics)


def failure_examples(
    questions: Sequence[Question],
    run: Run,
    k: int = max(DEFAULT_KS),
    n: int = 5,
    titles: Mapping[str, str] | None = None,
) -> list[Failure]:
    """Pick questions with imperfect recall@k: the worst of each type, then each second worst.

    Ties break on question id, so the same run always gives the same examples.
    """
    titles = titles or {}
    scores = score_questions(questions, run, (k,))
    metric = f"recall@{k}"
    by_type: dict[str, list[Question]] = {}
    for q in sorted(questions, key=lambda q: q.question_id):
        if q.question_id in scores and scores[q.question_id][metric] < 1:
            by_type.setdefault(q.question_type, []).append(q)

    candidates = []
    for group in by_type.values():
        group.sort(key=lambda q: scores[q.question_id][metric])
        for turn, q in enumerate(group):
            candidates.append((turn, scores[q.question_id][metric], q.question_id, q))
    candidates.sort(key=lambda c: c[:3])

    failures = []
    for _, recall, question_id, q in candidates[:n]:
        doc_ids = run[question_id].doc_ids
        rank_of = {doc_id: rank for rank, doc_id in enumerate(doc_ids, start=1)}
        failures.append(
            Failure(
                question_id=question_id,
                question_type=q.question_type,
                question=q.question,
                k=k,
                recall=recall,
                gold=[
                    GoldResult(doc_id=g, title=titles.get(g), rank=rank_of.get(g))
                    for g in q.gold_doc_ids
                ],
                retrieved=doc_ids[:k],
            )
        )
    return failures


def percentile(values: Sequence[float], percent: float) -> float:
    """Interpolate linearly between the two closest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def _discount(rank: int) -> float:
    return 1 / math.log2(rank + 1)


def bootstrap_means(rows: Sequence[Scores], resamples: int, seed: int) -> dict[str, Estimate]:
    """Bootstrap the mean of every metric, using the same resampled questions for all of them."""
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    rng = random.Random(seed)
    n = len(rows)
    columns = {name: [row[name] for row in rows] for name in rows[0]}
    means: dict[str, list[float]] = {name: [] for name in columns}
    for _ in range(resamples):
        picks = rng.choices(range(n), k=n)
        for name, column in columns.items():
            means[name].append(math.fsum(column[i] for i in picks) / n)
    return {
        name: Estimate(
            mean=math.fsum(column) / n,
            low=percentile(means[name], 2.5),
            high=percentile(means[name], 97.5),
        )
        for name, column in columns.items()
    }


def load_titles(doc_ids: Iterable[str]) -> dict[str, str]:
    path = load_config().paths.documents
    if not path.exists():
        return {}
    return dict(
        duckdb.execute(
            """select doc_id, string_agg(title, ' / ') from read_parquet(?)
               where list_contains(?, doc_id) group by doc_id""",
            [str(path), list(doc_ids)],
        ).fetchall()
    )


def format_report(report: Report) -> str:
    names = list(report.overall.metrics)
    overall = _table(
        ["metric", "mean", "95% interval"],
        [
            [_label(name), f"{e.mean:.3f}", f"{e.low:.3f} to {e.high:.3f}"]
            for name, e in report.overall.metrics.items()
        ],
    )
    parts = [
        f"{report.overall.n} questions scored, {report.unlabelled} left out (no gold documents). "
        f"Fewest documents returned for a question: {report.fewest_returned}. Document level: a "
        "gold document counts as found when any of its chunks is ranked.",
        overall,
    ]
    for heading, groups in (("question type", report.by_type), ("source", report.by_source)):
        rows = []
        for group_name, group in groups.items():
            cells = []
            for name in names:
                e = group.metrics[name]
                interval = f" ({e.low:.2f} to {e.high:.2f})" if name.startswith("recall") else ""
                cells.append(f"{e.mean:.3f}{interval}")
            rows.append([group_name, str(group.n), *cells])
        parts.append(_table([heading, "n", *map(_label, names)], rows))
    if report.latency:
        t = report.latency
        row = [str(t.n), f"{t.p50:.1f}", f"{t.p95:.1f}", f"{t.p99:.1f}"]
        parts.append(_table(["latency n", "P50 ms", "P95 ms", "P99 ms"], [row]))
    return "\n\n".join(parts)


def format_comparison(comparison: Comparison) -> str:
    return _table(
        ["metric", "mean difference", "95% interval", "improved", "worsened", "tied"],
        [
            [
                _label(name), f"{d.mean:+.3f}", f"{d.low:+.3f} to {d.high:+.3f}",
                str(d.improved), str(d.worsened), str(d.tied),
            ]
            for name, d in comparison.metrics.items()
        ],
    )  # fmt: skip


def format_failures(failures: Sequence[Failure], shown: int = 5) -> str:
    lines = []
    for f in failures:
        question = " ".join(f.question.split())
        lines.append(
            f"- **{f.question_id}** ({f.question_type}), recall@{f.k} {f.recall:.2f}: {question}"
        )
        for g in f.gold:
            title = f" {g.title}" if g.title else ""
            found = f"rank {g.rank}" if g.rank else "not retrieved"
            lines.append(f"  - gold `{g.doc_id}`{title} ({found})")
        top = ", ".join(f"`{doc_id}`" for doc_id in f.retrieved[:shown]) or "nothing"
        lines.append(f"  - top retrieved: {top}")
    return "\n".join(lines)


def _label(metric: str) -> str:
    return {"mrr": "MRR"}.get(metric, metric.replace("ndcg", "nDCG"))


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="retrieval_metrics", description="Score a retrieval run against gold documents."
    )
    parser.add_argument("run", type=Path, help="JSONL file of retrievals")
    parser.add_argument("--split", choices=["dev", "test", "all"], required=True)
    parser.add_argument("--compare", type=Path, metavar="OTHER", help="report RUN minus OTHER")
    parser.add_argument("--json", type=Path, metavar="OUT", help="also write the results here")
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--failures", type=int, default=5, help="number of examples to show")
    args = parser.parse_args(argv)

    try:
        split_file = load_config().paths.eval_sets / "split.json"
        questions = select_questions(load_questions(), args.split, split_file)
        run = load_run(args.run)
        report = evaluate(questions, run, args.k, args.resamples, args.seed)
        comparison = None
        if args.compare:
            other = load_run(args.compare)
            comparison = compare(questions, run, other, args.k, args.resamples, args.seed)
        failures: list[Failure] = []
        if args.split == "dev":  # "all" contains the test questions, which must not inform choices
            gold = {doc_id for q in questions for doc_id in q.gold_doc_ids}
            failures = failure_examples(
                questions, run, max(args.k), args.failures, load_titles(gold)
            )
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")

    print(f"### {args.run.stem}, {args.split} split\n\n{format_report(report)}")
    if comparison:
        print(f"\n#### {args.run.stem} minus {args.compare.stem}, {comparison.n} questions\n")
        print(format_comparison(comparison))
    if failures:
        print(f"\n#### Failure examples\n\n{format_failures(failures)}")
    if args.json:
        result = {
            "run": str(args.run),
            "split": args.split,
            "resamples": args.resamples,
            "seed": args.seed,
            "report": report.model_dump(),
            "compared_with": str(args.compare) if args.compare else None,
            "comparison": comparison.model_dump() if comparison else None,
            "failures": [f.model_dump() for f in failures],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
