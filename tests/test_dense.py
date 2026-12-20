import numpy as np
import pytest

pytest.importorskip("sentence_transformers", reason="needs the embeddings dependency group")

from enterprise_qa.dense import top_k  # noqa: E402


def test_top_k_is_sorted_and_exact():
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8], [-1, 0]], dtype=np.float32)
    rows, scores = top_k(vectors, np.array([1, 0], dtype=np.float32), 3)
    assert rows.tolist() == [0, 2, 1]
    assert scores.tolist() == pytest.approx([1, 0.6, 0])


def test_top_k_larger_than_the_collection():
    rows, _ = top_k(np.eye(2, dtype=np.float32), np.array([0, 1], dtype=np.float32), 10)
    assert rows.tolist() == [1, 0]
