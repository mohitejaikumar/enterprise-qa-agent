"""Answer regression suite: dev questions the system answers correctly in every one of k runs.

pass^k: a question is in the suite only if all k answers to it were judged correct. A change is
checked by answering the suite questions once and judging correctness alone. Even the unchanged
system misses some suite questions, because answers vary from run to run, so the bar comes from
leave-one-out: build the suite from k - 1 runs and score the run left out.

    uv run python -m enterprise_qa.answer_suite build JUDGED.jsonl ... [--out FILE]
    uv run python -m enterprise_qa.answer_suite check JUDGED.jsonl [--suite FILE]

Questions are copied into the suite, not moved: they stay in the dev set. The suite costs money
to run, so it is run by hand before large changes, not in CI.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from enterprise_qa.config import load_config

SUITE_FILE = "answer-suite.json"
MARGIN = 0.02  # below the worst left-out run, about 5 suite questions


class Suite(BaseModel):
    k: int
    runs: list[str]
    question_ids: list[str]
    pass_at_1: list[float]  # correctness of each run over all its questions
    left_out_pass_rates: list[float]  # run i on the suite built from the other runs
    bar: float  # a check fails below this pass rate


def read_correct(path: Path) -> dict[str, bool]:
    """Question id to whether the judge found the answer correct. Unjudged counts as wrong."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {r["question_id"]: bool(r["correct"]) for r in rows}


def passing_all(runs: Sequence[Mapping[str, bool]]) -> list[str]:
    ids = set.intersection(*(set(r) for r in runs))
    return sorted(q for q in ids if all(r[q] for r in runs))


def pass_rate(run: Mapping[str, bool], ids: Sequence[str]) -> float:
    return sum(run.get(q, False) for q in ids) / len(ids)


def build(paths: Sequence[Path]) -> Suite:
    if len(paths) < 3:
        raise SystemExit("need at least 3 judged runs")
    runs = [read_correct(p) for p in paths]
    left_out = [
        pass_rate(run, passing_all([r for j, r in enumerate(runs) if j != i]))
        for i, run in enumerate(runs)
    ]
    return Suite(
        k=len(runs),
        runs=[p.name for p in paths],
        question_ids=passing_all(runs),
        pass_at_1=[sum(r.values()) / len(r) for r in runs],
        left_out_pass_rates=left_out,
        bar=round(min(left_out) - MARGIN, 3),
    )


def check(path: Path, suite: Suite) -> tuple[float, list[str]]:
    run = read_correct(path)
    failed = [q for q in suite.question_ids if not run.get(q, False)]
    return pass_rate(run, suite.question_ids), failed


def suite_path() -> Path:
    return load_config().paths.baselines / SUITE_FILE


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="Answer regression suite (pass^k)")
    commands = cli.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="suite from k judged runs of the same system")
    b.add_argument("judged", type=Path, nargs="+")
    b.add_argument("--out", type=Path)
    c = commands.add_parser("check", help="score one judged run on the suite")
    c.add_argument("judged", type=Path)
    c.add_argument("--suite", type=Path)
    args = cli.parse_args(argv)

    if args.command == "build":
        suite = build(args.judged)
        out = args.out or suite_path()
        out.write_text(suite.model_dump_json(indent=2) + "\n")
        print(
            f"pass^{suite.k}: {len(suite.question_ids)} questions; pass@1 per run "
            f"{', '.join(f'{x:.3f}' for x in suite.pass_at_1)}; left-out pass rates "
            f"{', '.join(f'{x:.3f}' for x in suite.left_out_pass_rates)}; bar {suite.bar}; "
            f"wrote {out}"
        )
        return
    suite = Suite.model_validate_json((args.suite or suite_path()).read_text())
    rate, failed = check(args.judged, suite)
    print(f"{rate:.3f} of {len(suite.question_ids)} suite questions correct (bar {suite.bar})")
    if failed:
        print("failed:", " ".join(failed))
    if rate < suite.bar:
        sys.exit(1)


if __name__ == "__main__":
    main()
