"""Two judged answer runs on the same questions, paired (EVALS E41, E45).

    uv run python -m enterprise_qa.answer_compare BASE_JUDGED.jsonl NEW_JUDGED.jsonl

Prints correctness and completeness of each run, NEW minus BASE with a paired bootstrap 95%
interval, the answers that turned right and wrong, and correctness by question type. Only
questions judged in both files count.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enterprise_qa.retrieval_metrics import bootstrap_means

METRICS = ("correctness", "completeness")


def scores(row: Mapping[str, Any]) -> dict[str, float]:
    """Correctness from the binary verdict; completeness from the judge's share of facts."""
    completeness = (row.get("scores") or {}).get("completeness") or [0.0]
    return {"correctness": float(bool(row["correct"])), "completeness": float(completeness[0])}


def read(path: Path) -> dict[str, dict[str, Any]]:
    return {r["question_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def compare(base: Mapping[str, Mapping], new: Mapping[str, Mapping]) -> dict[str, Any]:
    ids = sorted(base.keys() & new.keys())
    a = {q: scores(base[q]) for q in ids}
    b = {q: scores(new[q]) for q in ids}
    delta = bootstrap_means([{m: b[q][m] - a[q][m] for m in METRICS} for q in ids], 2_000, 0)
    return {
        "n": len(ids),
        "base": {m: sum(a[q][m] for q in ids) / len(ids) for m in METRICS},
        "new": {m: sum(b[q][m] for q in ids) / len(ids) for m in METRICS},
        "delta": {m: delta[m].model_dump() for m in METRICS},
        "turned right": [q for q in ids if b[q]["correctness"] > a[q]["correctness"]],
        "turned wrong": [q for q in ids if b[q]["correctness"] < a[q]["correctness"]],
    }


def by_type(base: Mapping[str, Mapping], new: Mapping[str, Mapping]) -> dict[str, tuple]:
    """Question type → (n, base correctness, new correctness)."""
    out: dict[str, list] = {}
    for q in sorted(base.keys() & new.keys()):
        row = out.setdefault(base[q]["question_type"], [0, 0, 0])
        row[0] += 1
        row[1] += bool(base[q]["correct"])
        row[2] += bool(new[q]["correct"])
    return {t: (n, a / n, b / n) for t, (n, a, b) in out.items()}


def main() -> None:
    cli = argparse.ArgumentParser(description="two judged answer runs, paired")
    cli.add_argument("base", type=Path)
    cli.add_argument("new", type=Path)
    args = cli.parse_args()
    base, new = read(args.base), read(args.new)
    result = compare(base, new)
    print(f"\n{result['n']} questions judged in both\n")
    print("| Metric | Base | New | New − base, paired 95% |\n| --- | ---: | ---: | --- |")
    for m in METRICS:
        d = result["delta"][m]
        print(f"| {m} | {result['base'][m]:.3f} | {result['new'][m]:.3f} | "
              f"{d['mean']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f}) |")  # fmt: skip
    print(f"\nTurned right: {len(result['turned right'])}; turned wrong: "
          f"{len(result['turned wrong'])}")  # fmt: skip
    print("right:", " ".join(result["turned right"]))
    print("wrong:", " ".join(result["turned wrong"]))
    print("\nCorrectness by type (n, base → new):")
    for t, (n, a, b) in sorted(by_type(base, new).items()):
        print(f"- {t} ({n}): {a:.3f} → {b:.3f}")


if __name__ == "__main__":
    main()
