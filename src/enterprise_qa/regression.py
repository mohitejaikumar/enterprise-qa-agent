"""Fail when the saved retrieval run scores below the recorded baseline on the dev split.

CI has no corpus or search index, so it scores the run committed in baselines/ and does not search
again. After changing retrieval, search again and check the new run before updating.

    uv run python -m enterprise_qa.regression check  [RUN.jsonl]
    uv run python -m enterprise_qa.regression update RUN.jsonl [--allow-lower]
"""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import SPLIT_FILE
from enterprise_qa.retrieval_metrics import Run, evaluate, load_run, select_questions
from enterprise_qa.schemas import Question

KS = (5, 10)
METRICS = ("recall@5", "recall@10", "mrr")
TOLERANCE = 1e-9  # allows float rounding, far below the effect of one question
RUN_FILE = "retrieval-dev.jsonl"
BASELINE_FILE = "retrieval-dev.json"

Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Result(BaseModel):
    """Scores of one run over the dev split."""

    model_config = ConfigDict(extra="forbid")

    scored: int  # dev questions with gold documents
    unlabelled: int
    metrics: dict[str, Share]


class Baseline(Result):
    """The minimum scores, tied to the committed run they came from."""

    system: str
    run_sha256: str


def run_path() -> Path:
    return load_config().paths.baselines / RUN_FILE


def baseline_path() -> Path:
    return load_config().paths.baselines / BASELINE_FILE


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_baseline() -> Baseline:
    baseline = Baseline.model_validate_json(baseline_path().read_text())
    if baseline.metrics.keys() != set(METRICS):
        raise ValueError(f"{BASELINE_FILE} must hold exactly {', '.join(METRICS)}")
    return baseline


def dev_questions() -> list[Question]:
    return select_questions(load_questions(), "dev", load_config().paths.eval_sets / SPLIT_FILE)


def score_run(questions: Sequence[Question], run: Run) -> Result:
    report = evaluate(questions, run, KS, resamples=1)  # only the means are used
    return Result(
        scored=report.overall.n,
        unlabelled=report.unlabelled,
        metrics={name: report.overall.metrics[name].mean for name in METRICS},
    )


def lower_metrics(baseline: Result, now: Result) -> list[str]:
    return [m for m in METRICS if now.metrics[m] < baseline.metrics[m] - TOLERANCE]


def format_table(baseline: Result, now: Result) -> str:
    lower = lower_metrics(baseline, now)
    lines = ["| metric | baseline | now | result |", "| --- | ---: | ---: | --- |"]
    for m in METRICS:
        result = "LOWER" if m in lower else "ok"
        lines.append(f"| {m} | {baseline.metrics[m]:.4f} | {now.metrics[m]:.4f} | {result} |")
    return "\n".join(lines)


def trim_run(questions: Sequence[Question], run: Run) -> str:
    """JSONL of the given questions only, with the fewest ids that keep every checked metric.

    That is the top 10, or down to the first gold document when it ranks lower, for MRR.
    """
    lines = []
    for q in questions:
        retrieval = run[q.question_id]
        ranks = (i for i, d in enumerate(retrieval.doc_ids, start=1) if d in q.gold_doc_ids)
        depth = max(max(KS), next(ranks, 0))
        trimmed = retrieval.model_copy(update={"doc_ids": retrieval.doc_ids[:depth]})
        lines.append(trimmed.model_dump_json(exclude={"latency_ms"}) + "\n")
    return "".join(lines)


def check(path: Path | None) -> list[str]:
    """Print the scores next to the baseline and return the reasons to fail.

    Without a path, the committed run is scored and must be the one the baseline came from.
    """
    baseline = load_baseline()
    now = score_run(dev_questions(), load_run(path or run_path()))
    print(f"{path or RUN_FILE} against baseline {baseline.system}, {now.scored} dev questions\n")
    print(format_table(baseline, now), flush=True)

    problems = [f"{m} is below its baseline" for m in lower_metrics(baseline, now)]
    if (now.scored, now.unlabelled) != (baseline.scored, baseline.unlabelled):
        problems.append(
            f"scored {now.scored} questions and left out {now.unlabelled}, "
            f"but the baseline has {baseline.scored} and {baseline.unlabelled}"
        )
    if path is None and sha256(run_path()) != baseline.run_sha256:
        problems.append(f"{RUN_FILE} is not the run the baseline came from; use `update`")
    return problems


def update(path: Path, allow_lower: bool) -> None:
    """Replace the committed run and baseline, unless a checked metric would go down."""
    questions, run = dev_questions(), load_run(path)
    now = score_run(questions, run)
    if baseline_path().exists():
        old = load_baseline()
        print(format_table(old, now))
        if (lower := lower_metrics(old, now)) and not allow_lower:
            raise ValueError(f"{', '.join(lower)} would go down; pass --allow-lower to accept that")

    run_path().parent.mkdir(parents=True, exist_ok=True)
    run_path().write_text(trim_run(questions, run))
    baseline = Baseline(**now.model_dump(), system=path.stem, run_sha256=sha256(run_path()))
    baseline_path().write_text(baseline.model_dump_json(indent=2) + "\n")
    print(f"wrote {run_path()} and {baseline_path()}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="regression", description="Compare a retrieval run with the recorded dev baseline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="fail if a metric is below the baseline")
    checking.add_argument("run", type=Path, nargs="?", help="default: the committed run")
    updating = commands.add_parser("update", help="make a run the new committed baseline")
    updating.add_argument("run", type=Path)
    updating.add_argument("--allow-lower", action="store_true", help="accept a lower baseline")
    args = parser.parse_args(argv)

    try:
        if args.command == "update":
            update(args.run, args.allow_lower)
        elif problems := check(args.run):
            sys.exit("\nFAILED\n" + "\n".join(f"- {p}" for p in problems))
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
