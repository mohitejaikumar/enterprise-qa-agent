import numpy as np
import pytest

from enterprise_qa import acl_eval


def test_subset_runs_keep_their_names_and_full_runs_get_their_own():
    assert acl_eval.out_path("measure", "dev", "subset", "jsonl").name == "measure-dev.jsonl"
    assert acl_eval.out_path("measure", "dev", "full", "jsonl").name == "measure-dev-full.jsonl"
    assert acl_eval.out_path("unchanged", "dev", "full", "json").name == "unchanged-dev-full.json"
    assert acl_eval.out_path("latency", "dev", "subset", "json").name == "latency-dev.json"
    assert acl_eval.out_path("attacks", "dev", "full", "jsonl").name == "attacks-dev-full.jsonl"
    assert acl_eval.metrics_path("dev", "subset").name == "acl-dev.json"
    assert acl_eval.metrics_path("dev", "full").name == "acl-dev-full.json"
    assert acl_eval.out_path("ef", "dev", "full", "json").parent == acl_eval.cache_dir()


@pytest.mark.parametrize("block", [1, 7, 64, 1_000])
def test_blockwise_scores_equal_one_matrix_product(block):
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((300, 16)).astype(np.float16)
    vector = rng.standard_normal(16).astype(np.float32)
    want = matrix.astype(np.float32) @ vector
    np.testing.assert_allclose(acl_eval.blockwise_scores(matrix, vector, block), want, atol=1e-5)


def test_blockwise_exact_top_k_matches_brute_force_with_and_without_a_mask():
    rng = np.random.default_rng(1)
    matrix = rng.standard_normal((500, 8)).astype(np.float16)
    vector = rng.standard_normal(8).astype(np.float32)
    ids = [f"c{i}" for i in range(len(matrix))]
    mask = rng.random(len(matrix)) < 0.1
    brute = matrix.astype(np.float32) @ vector
    scores = acl_eval.blockwise_scores(matrix, vector, block=37)
    for m in (None, mask):
        allowed = np.arange(len(ids)) if m is None else np.flatnonzero(m)
        want = [ids[i] for i in allowed[np.argsort(-brute[allowed], kind="stable")][:20]]
        assert acl_eval.top_k(scores, ids, m, 20) == want


def test_top_k_never_returns_more_than_the_mask_allows():
    scores = np.array([0.9, 0.1, 0.5, 0.7], dtype=np.float32)
    ids = ["a", "b", "c", "d"]
    assert acl_eval.top_k(scores, ids, np.array([False, True, True, False]), 300) == ["c", "b"]
    assert acl_eval.top_k(scores, ids, np.zeros(4, dtype=bool), 300) == []
    assert acl_eval.top_k(scores, ids, None, 2) == ["a", "d"]


def test_the_full_corpus_scores_once_per_question_vector():
    bench = acl_eval.Bench.__new__(acl_eval.Bench)  # no OpenSearch: only the scoring cache
    bench.corpus, bench._scored = "full", None
    bench.vectors = np.eye(3, dtype=np.float16)
    calls = []
    real = acl_eval.blockwise_scores

    def counting(matrix, vector, block=acl_eval.BLOCK):
        calls.append(1)
        return real(matrix, vector, block)

    acl_eval.blockwise_scores, saved = counting, acl_eval.blockwise_scores
    try:
        v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        bench.scores(v), bench.scores(v)
        bench.scores(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    finally:
        acl_eval.blockwise_scores = saved
    assert len(calls) == 2
