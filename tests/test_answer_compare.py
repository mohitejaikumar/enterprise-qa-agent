from enterprise_qa.answer_compare import by_type, compare


def row(correct: bool, completeness: float, kind: str = "basic") -> dict:
    return {"correct": correct, "question_type": kind, "scores": {"completeness": [completeness]}}


def test_compare_pairs_only_shared_questions_and_lists_flips() -> None:
    base = {"a": row(False, 0.0), "b": row(True, 1.0), "c": row(True, 1.0), "only": row(True, 1)}
    new = {"a": row(True, 1.0), "b": row(False, 0.5), "c": row(True, 1.0)}
    result = compare(base, new)
    assert result["n"] == 3
    assert result["turned right"] == ["a"] and result["turned wrong"] == ["b"]
    assert result["delta"]["correctness"]["mean"] == 0.0
    assert abs(result["delta"]["completeness"]["mean"] - 0.5 / 3) < 1e-9


def test_by_type_counts_correct_answers_per_type() -> None:
    base = {"a": row(False, 0, "semantic"), "b": row(True, 1, "semantic")}
    new = {"a": row(True, 1, "semantic"), "b": row(True, 1, "semantic")}
    assert by_type(base, new) == {"semantic": (2, 0.5, 1.0)}
