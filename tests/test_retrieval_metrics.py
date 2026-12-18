import json

import pytest

from enterprise_qa import retrieval_metrics as rm
from enterprise_qa.config import load_config
from enterprise_qa.schemas import Question, Retrieval


def question(qid, gold, question_type="basic", sources=("slack",)):
    return Question(
        question_id=qid, question_type=question_type, sources=sources, question=f"Text of {qid}?",
        gold_doc_ids=tuple(gold), gold_answer="", answer_facts=(),
    )  # fmt: skip


def make_run(**docs):
    return {q: Retrieval(question_id=q, doc_ids=list(ids)) for q, ids in docs.items()}


def write_run(path, run):
    path.write_text("".join(r.model_dump_json() + "\n" for r in run.values()))
    return path


# Discounts by rank: 1 -> 1, 2 -> 0.6309298, 3 -> 0.5, 4 -> 0.4306766, 5 -> 0.3868528


def test_single_gold_at_rank_three():
    assert rm.score("abcde", ["c"], [2, 5]) == pytest.approx(
        {
            "mrr": 0.3333333,
            "recall@2": 0.0, "precision@2": 0.0, "ndcg@2": 0.0,
            "recall@5": 1.0, "precision@5": 0.2, "ndcg@5": 0.5,
        }
    )  # fmt: skip


def test_several_gold_documents_at_ranks_two_and_four():
    scores = rm.score("xaybz", ["a", "b", "missed"], [5])
    assert scores["mrr"] == 0.5
    assert scores["recall@5"] == pytest.approx(0.6666667)
    assert scores["precision@5"] == pytest.approx(0.4)
    # (0.6309298 + 0.4306766) / (1 + 0.6309298 + 0.5) = 1.0616064 / 2.1309298
    assert scores["ndcg@5"] == pytest.approx(0.4981893, abs=1e-6)


def test_more_gold_documents_than_k_can_still_reach_full_ndcg():
    scores = rm.score("abcd", "abcd", [2])
    assert scores["ndcg@2"] == pytest.approx(1.0)
    assert scores["recall@2"] == 0.5
    assert scores["precision@2"] == 1.0


def test_fewer_than_k_results_keep_k_as_the_precision_denominator():
    scores = rm.score("ab", ["a"], [10])
    assert (scores["recall@10"], scores["precision@10"], scores["ndcg@10"]) == (1.0, 0.1, 1.0)


def test_reciprocal_rank_looks_beyond_k():
    scores = rm.score("abcdefgh", ["h"], [5])
    assert scores["mrr"] == 0.125
    assert scores["recall@5"] == 0.0


@pytest.mark.parametrize("doc_ids", ["xyz", ""])
def test_no_hits_score_zero(doc_ids):
    assert set(rm.score(doc_ids, ["a"], [5]).values()) == {0.0}


def test_missing_question_is_an_error():
    with pytest.raises(ValueError, match="q2"):
        rm.evaluate([question("q1", "a"), question("q2", "b")], make_run(q1="a"))


def test_missing_unlabelled_question_is_an_error():
    with pytest.raises(ValueError, match="q2"):
        rm.evaluate([question("q1", "a"), question("q2", "", "high_level")], make_run(q1="a"))


def test_duplicate_document_ids_are_an_error():
    with pytest.raises(ValueError, match="q1.*duplicate"):
        rm.evaluate([question("q1", "a")], make_run(q1="aba"))


def test_question_listed_twice_in_a_run_file_is_an_error(tmp_path):
    path = write_run(tmp_path / "run.jsonl", make_run(q1="a"))
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="q1 appears twice"):
        rm.load_run(path)


def test_unlabelled_questions_are_counted_but_not_averaged():
    questions = [
        question("q1", "a"),
        question("q2", "b"),
        question("q3", "", "info_not_found"),
        question("q4", "", "high_level"),
    ]
    report = rm.evaluate(questions, make_run(q1="a", q2="x", q3="x", q4="x"))
    assert report.overall.n == 2
    assert report.unlabelled == 2
    assert report.overall.metrics["recall@5"].mean == 0.5
    assert report.overall.metrics["mrr"].mean == 0.5
    assert report.by_type.keys() == {"basic"}


def test_breakdown_counts_a_question_in_each_of_its_sources():
    questions = [
        question("q1", "a", "basic", ("slack", "jira")),
        question("q2", "b", "semantic", ("slack",)),
    ]
    report = rm.evaluate(questions, make_run(q1="a", q2="x"))
    recall = {
        name: (group.n, group.metrics["recall@5"].mean)
        for name, group in (report.by_type | report.by_source).items()
    }
    assert recall == {"basic": (1, 1.0), "semantic": (1, 0.0), "slack": (2, 0.5), "jira": (1, 1.0)}


def test_interval_matches_the_binomial_for_hits_and_misses():
    # 50 hits in 100: standard error 0.05, so about 0.5 +- 0.098.
    questions = [question(f"q{i}", "a") for i in range(100)]
    run = make_run(**{f"q{i}": "a" if i < 50 else "x" for i in range(100)})
    estimate = rm.evaluate(questions, run).overall.metrics["recall@5"]
    assert estimate.mean == 0.5
    assert estimate.low == pytest.approx(0.402, abs=0.02)
    assert estimate.high == pytest.approx(0.598, abs=0.02)
    assert rm.evaluate(questions, run).overall.metrics["recall@5"] == estimate


def test_comparison_is_paired_and_reads_as_a_minus_b():
    questions = [question(f"q{i}", "a") for i in range(1, 5)] + [question("q5", "", "high_level")]
    a = make_run(q1="a", q2="a", q3="xa", q4="x", q5="")
    b = make_run(q1="x", q2="xa", q3="a", q4="x", q5="")
    result = rm.compare(questions, a, b)
    assert result.n == 4
    recall, mrr = result.metrics["recall@5"], result.metrics["mrr"]
    assert (recall.mean, recall.improved, recall.worsened, recall.tied) == (0.25, 1, 0, 3)
    # Reciprocal rank differences: +1, +0.5, -0.5, 0
    assert (mrr.mean, mrr.improved, mrr.worsened, mrr.tied) == (0.25, 2, 1, 1)
    assert mrr.low < 0 < mrr.high


def test_gain_on_every_question_gives_an_interval_above_zero():
    # Ranks 1 and 2 against 2 and 4 gain 0.5 and 0.25, which bound every resampled mean.
    questions = [question("q1", "a"), question("q2", "a")]
    result = rm.compare(questions, make_run(q1="a", q2="xa"), make_run(q1="xa", q2="xyza"))
    mrr = result.metrics["mrr"]
    assert (mrr.mean, mrr.low, mrr.high) == (0.375, 0.25, 0.5)


def test_latency_percentiles_ignore_questions_without_a_timing():
    questions = [question(f"q{i}", "a") for i in range(6)]
    run = {
        f"q{i}": Retrieval(question_id=f"q{i}", doc_ids=["a"], latency_ms=ms)
        for i, ms in enumerate([50, 10, 40, 20, 30, None])
    }
    latency = rm.evaluate(questions, run).latency
    # Five sorted values: P95 sits at position 3.8, P99 at 3.96.
    assert latency.n == 5
    assert (latency.p50, latency.p95, latency.p99) == pytest.approx((30, 48, 49.6))
    assert rm.evaluate(questions[:1], make_run(q0="a")).latency is None


def test_failures_spread_across_types_before_repeating_one():
    questions = [
        question("q1", "a", "basic"),
        question("q2", "a", "basic"),
        question("q3", "ab", "semantic"),
        question("q4", "a", "constrained"),
        question("q5", "", "high_level"),
    ]
    run = make_run(q1="xyz", q2="x", q3="xa", q4="a", q5="")
    failures = rm.failure_examples(questions, run, k=2, n=3, titles={"a": "Title A"})
    assert [(f.question_id, f.recall) for f in failures] == [("q1", 0.0), ("q3", 0.5), ("q2", 0.0)]
    assert failures[0].retrieved == ["x", "y"]
    assert [(g.doc_id, g.title, g.rank) for g in failures[1].gold] == [
        ("a", "Title A", 2),
        ("b", None, None),
    ]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """A benchmark of two dev questions and one test question, all answered by document "a"."""
    questions = [question("q1", "a"), question("q2", "a"), question("q3", "a")]
    (tmp_path / "split.json").write_text(json.dumps({"dev": ["q1", "q2"], "test": ["q3"]}))
    monkeypatch.setattr(load_config().paths, "eval_sets", tmp_path)
    monkeypatch.setattr(rm, "load_questions", lambda: questions)
    monkeypatch.setattr(rm, "load_titles", lambda ids: {"a": "Title A"})
    write_run(tmp_path / "new.jsonl", make_run(q1="a", q2="x", q3="x"))
    write_run(tmp_path / "old.jsonl", make_run(q1="x", q2="x", q3="x"))
    return tmp_path


def test_cli_prints_dev_tables_comparison_and_failures(cli, capsys):
    out = cli / "out" / "new.json"
    rm.main([
        str(cli / "new.jsonl"), "--split", "dev", "--compare", str(cli / "old.jsonl"),
        "--json", str(out), "--k", "5",
    ])  # fmt: skip
    printed = capsys.readouterr().out
    assert "| recall@5 | 0.500 |" in printed
    assert "| recall@5 | +0.500 |" in printed
    assert "**q2**" in printed and "Title A" in printed and "**q1**" not in printed
    result = json.loads(out.read_text())
    assert result["report"]["overall"]["n"] == 2
    assert result["comparison"]["metrics"]["recall@5"]["improved"] == 1


@pytest.mark.parametrize("split", ["test", "all"])
def test_cli_never_shows_failures_when_test_questions_are_included(cli, capsys, split):
    out = cli / "out.json"
    rm.main([str(cli / "new.jsonl"), "--split", split, "--json", str(out)])
    assert "Text of" not in capsys.readouterr().out
    assert json.loads(out.read_text())["failures"] == []


def test_cli_reports_a_missing_question_as_an_error(cli):
    write_run(cli / "short.jsonl", make_run(q1="a"))
    with pytest.raises(SystemExit, match="q2"):
        rm.main([str(cli / "short.jsonl"), "--split", "dev"])
