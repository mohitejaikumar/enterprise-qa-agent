import json

import pytest

from enterprise_qa import regression
from enterprise_qa.config import load_config
from enterprise_qa.eval_sets import load_split
from enterprise_qa.retrieval_metrics import load_run
from enterprise_qa.schemas import Question, Retrieval


def question(qid, gold):
    return Question(
        question_id=qid, question_type="basic" if gold else "high_level", sources=("slack",),
        question="?", gold_doc_ids=tuple(gold), gold_answer="", answer_facts=(),
    )  # fmt: skip


QUESTIONS = [question("q1", "a"), question("q2", "b"), question("q3", ""), question("test1", "a")]
DEEP = [f"x{i}" for i in range(14)] + ["b", "y"]  # gold document b at rank 15
GOOD = {"q1": ["a", "x"], "q2": DEEP, "q3": ["x"], "test1": ["a"]}
WORSE = GOOD | {"q1": ["x", "y"]}


def write_run(path, docs):
    rows = [Retrieval(question_id=q, doc_ids=d, latency_ms=5) for q, d in docs.items()]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    return str(path)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A benchmark of three dev questions and one test question, with GOOD as the baseline."""
    (tmp_path / "split.json").write_text(json.dumps({"dev": ["q1", "q2", "q3"], "test": ["test1"]}))
    monkeypatch.setattr(load_config().paths, "eval_sets", tmp_path)
    monkeypatch.setattr(load_config().paths, "baselines", tmp_path / "baselines")
    monkeypatch.setattr(regression, "load_questions", lambda: QUESTIONS)
    regression.main(["update", write_run(tmp_path / "good.jsonl", GOOD)])
    return tmp_path


def edit_baseline(**changes):
    path = regression.baseline_path()
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_committed_run_passes(repo, capsys):
    regression.main(["check"])
    assert "| recall@5 | 0.5000 | 0.5000 | ok |" in capsys.readouterr().out


def test_committed_run_holds_only_dev_questions_and_the_ids_the_metrics_need(repo):
    run = load_run(regression.run_path())
    assert {q: len(r.doc_ids) for q, r in run.items()} == {"q1": 2, "q2": 15, "q3": 1}
    assert regression.load_baseline().metrics["mrr"] == pytest.approx((1 + 1 / 15) / 2)


def test_worse_run_fails(repo, capsys):
    with pytest.raises(SystemExit) as failure:
        regression.main(["check", write_run(repo / "worse.jsonl", WORSE)])
    assert "recall@5 is below its baseline" in str(failure.value.code)
    assert "| recall@5 | 0.5000 | 0.0000 | LOWER |" in capsys.readouterr().out


def test_one_lower_metric_is_enough_to_fail(repo):
    lower_rank = write_run(repo / "rank2.jsonl", GOOD | {"q1": ["x", "a"]})
    with pytest.raises(SystemExit) as failure:
        regression.main(["check", lower_rank])
    assert "mrr is below" in str(failure.value.code) and "recall" not in str(failure.value.code)


def test_float_rounding_passes(repo):
    metrics = regression.load_baseline().metrics
    edit_baseline(metrics=metrics | {"mrr": metrics["mrr"] + 1e-12})
    regression.main(["check"])


@pytest.mark.parametrize(
    "docs, message",
    [({}, "3 questions missing"), ({"q1": ["a"], "q2": ["b"]}, "q3")],
)
def test_empty_run_or_missing_question_fails(repo, docs, message):
    with pytest.raises(SystemExit, match=message):
        regression.main(["check", write_run(repo / "short.jsonl", docs)])


def test_better_run_without_its_own_baseline_fails(repo):
    write_run(regression.run_path(), GOOD | {"q2": ["b"]})
    with pytest.raises(SystemExit, match="not the run the baseline came from"):
        regression.main(["check"])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"scored": 3}, "but the baseline has 3"),
        ({"metrics": {}}, "must hold exactly"),
        ({"metrics": {"recall@5": 0.1, "recall@10": 0.1, "mrr": float("nan")}}, "finite number"),
    ],
)
def test_unusable_baseline_fails(repo, changes, message):
    edit_baseline(**changes)
    with pytest.raises(SystemExit, match=message):
        regression.main(["check"])


def test_missing_baseline_fails(repo):
    regression.baseline_path().unlink()
    with pytest.raises(SystemExit, match="No such file"):
        regression.main(["check"])


def test_update_lowers_the_baseline_only_when_told_to(repo):
    before = {p: p.read_bytes() for p in regression.run_path().parent.iterdir()}
    worse = write_run(repo / "worse.jsonl", WORSE)
    with pytest.raises(SystemExit, match="--allow-lower"):
        regression.main(["update", worse])
    assert {p: p.read_bytes() for p in before} == before

    regression.main(["update", worse, "--allow-lower"])
    assert regression.load_baseline().system == "worse"
    regression.main(["check"])


def test_files_in_git_belong_together_and_hold_exactly_the_dev_split():
    assert regression.sha256(regression.run_path()) == regression.load_baseline().run_sha256
    assert sorted(load_run(regression.run_path())) == load_split()["dev"]
