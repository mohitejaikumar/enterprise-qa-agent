import pytest

from enterprise_qa import rerank_eval
from enterprise_qa.chunk_eval import fuse


def test_equal_weights_give_plain_rrf_order():
    bm25, dense = ["a", "b", "c", "d"], ["c", "e", "a"]
    assert rerank_eval.weighted_fuse(bm25, dense, 60, 0.5) == fuse([bm25, dense])


def test_a_heavier_bm25_weight_favours_its_top_hit():
    bm25, dense = ["a", "b"], ["b", "a"]
    assert rerank_eval.weighted_fuse(bm25, dense, 60, 0.8)[0] == "a"
    assert rerank_eval.weighted_fuse(bm25, dense, 60, 0.2)[0] == "b"


def test_reorder_sorts_the_head_and_keeps_the_tail():
    fused = ["a", "b", "c", "d", "e"]
    assert rerank_eval.reorder(fused, [0.1, 0.9, 0.5], 3) == ["b", "c", "a", "d", "e"]
    with pytest.raises(ValueError):
        rerank_eval.reorder(fused, [0.1], 3)


def test_folds_split_every_question_once():
    ids = [f"q{i}" for i in range(12)]
    parts = rerank_eval.folds(ids, 5, seed=1)
    assert len(parts) == 5
    assert sorted(q for part in parts for q in part) == sorted(ids)


def test_cross_validation_scores_each_fold_with_the_config_best_elsewhere(monkeypatch):
    monkeypatch.setattr(rerank_eval, "FOLDS", 2)
    monkeypatch.setattr(rerank_eval, "folds", lambda ids, n, seed: [["q0"], ["q1"]])
    # config A wins on q1 only, B on q0 only: each fold must get the other fold's winner
    table = {
        (60, 0.5): {"q0": {"recall@10": 0.0}, "q1": {"recall@10": 1.0}},
        (10, 0.3): {"q0": {"recall@10": 1.0}, "q1": {"recall@10": 0.0}},
    }
    held_out, chosen = rerank_eval.cross_validate(table, ["q0", "q1"], seed=0)
    assert chosen == [(60, 0.5), (10, 0.3)]
    assert held_out == {"q0": {"recall@10": 0.0}, "q1": {"recall@10": 0.0}}
