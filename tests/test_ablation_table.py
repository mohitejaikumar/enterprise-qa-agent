import importlib.util
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ablation_table.py"
spec = importlib.util.spec_from_file_location("ablation_table", SCRIPT)
assert spec and spec.loader
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def test_paired_difference_of_identical_runs_is_exactly_zero() -> None:
    boot = ablation.Bootstrap(resamples=500, seed=0)
    rows = [(float(i % 2), 1.0) for i in range(50)]
    d = boot.paired(rows, rows)
    assert (d.mean, d.low, d.high) == (0.0, 0.0, 0.0)


def test_paired_difference_of_a_constant_shift_has_no_spread() -> None:
    boot = ablation.Bootstrap(resamples=500, seed=0)
    base = [(i / 100, 1.0) for i in range(40)]
    shifted = [(p + 0.1, d) for p, d in base]
    d = boot.paired(shifted, base)
    assert d.mean == pytest.approx(0.1)
    assert d.low == pytest.approx(0.1) and d.high == pytest.approx(0.1)


def test_pairing_narrows_the_interval_against_unpaired_noise() -> None:
    """Hard and easy questions move both runs together; pairing must cancel that."""
    boot = ablation.Bootstrap(resamples=2_000, seed=1)
    base = [(1.0 if i < 30 else 0.0, 1.0) for i in range(60)]
    better = [(1.0 if i < 36 else 0.0, 1.0) for i in range(60)]
    paired = boot.paired(better, base)
    single = boot.one(better)
    assert paired.mean == pytest.approx(0.1)
    assert paired.high - paired.low < single.high - single.low


def test_pooled_ratio_weights_by_denominator() -> None:
    boot = ablation.Bootstrap(resamples=200, seed=0)
    rows = [(9.0, 10.0), (0.0, 0.0), (1.0, 10.0)]  # an abstention contributes nothing
    assert boot.one(rows).mean == pytest.approx(0.5)


def test_unpaired_percentile_difference_sign() -> None:
    boot = ablation.Bootstrap(resamples=500, seed=0)
    slow = [10.0 + i / 10 for i in range(100)]
    fast = [t - 3.0 for t in slow]
    d = boot.unpaired_percentile(fast, slow, 50)
    assert d.mean == pytest.approx(-3.0)
    assert d.low < -2.0 and d.high > -4.0 and not math.isnan(d.low)


def test_paired_rejects_different_question_sets() -> None:
    boot = ablation.Bootstrap(resamples=10, seed=0)
    with pytest.raises(ValueError):
        boot.paired([(1.0, 1.0)], [(1.0, 1.0), (0.0, 1.0)])


def test_metric_pairs_count_missing_answers_as_wrong_and_skip_abstentions() -> None:
    run = {
        "rows": {
            "q1": {"correct": True, "outcome": "full", "scores": {"faithfulness": [3, 4]}},
            "q2": {"correct": False, "outcome": "missing", "scores": {}},
            "q3": {"correct": True, "outcome": "marker", "scores": {}},
        }
    }
    ids = ["q1", "q2", "q3"]
    assert ablation.metric_pairs(run, "correctness", ids) == [(1.0, 1.0), (0.0, 1.0), (1.0, 1.0)]
    assert ablation.metric_pairs(run, "faithfulness", ids) == [(3.0, 4.0), (0.0, 0.0), (0.0, 0.0)]
