import json

from enterprise_qa import answer_suite


def write(tmp_path, name, correct):
    path = tmp_path / name
    rows = [{"question_id": q, "correct": c} for q, c in correct.items()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_suite_keeps_questions_correct_in_every_run_and_sets_the_bar(tmp_path):
    runs = [
        write(tmp_path, "r1", {"a": True, "b": True, "c": True, "d": False}),
        write(tmp_path, "r2", {"a": True, "b": True, "c": False, "d": True}),
        write(tmp_path, "r3", {"a": True, "b": True, "c": True, "d": None}),
    ]
    suite = answer_suite.build(runs)
    assert suite.question_ids == ["a", "b"]
    # r2 left out: the suite of r1 and r3 is a, b, c; r2 gets 2 of 3
    assert suite.left_out_pass_rates == [1.0, 2 / 3, 1.0]
    assert suite.bar == round(2 / 3 - answer_suite.MARGIN, 3)


def test_check_counts_missing_answers_as_failures(tmp_path):
    runs = [write(tmp_path, f"r{i}", {"a": True, "b": True}) for i in range(3)]
    suite = answer_suite.build(runs)
    rate, failed = answer_suite.check(write(tmp_path, "new", {"a": True}), suite)
    assert rate == 0.5 and failed == ["b"]
