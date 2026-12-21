import numpy as np
import pytest

from enterprise_qa import embed_eval
from enterprise_qa.embed_eval import MODELS, OpenAIEmbedder


class FakeResponse:
    def __init__(self, texts):
        self.data = [
            type("Item", (), {"index": i, "embedding": [float(len(t)), 1.0]})()
            for i, t in reversed(list(enumerate(texts)))
        ]
        self.usage = type("Usage", (), {"total_tokens": 10 * len(texts)})()


class FakeLedger:
    def __init__(self):
        self.checked, self.recorded = [], []

    def check(self, provider, usd):
        self.checked.append(usd)

    def record(self, **entry):
        self.recorded.append(entry)


@pytest.fixture
def fake_openai(monkeypatch):
    calls = []
    embedder = OpenAIEmbedder.__new__(OpenAIEmbedder)
    embedder.model = MODELS["openai-3-small"]
    embedder.price = embed_eval.load_config().prices["text-embedding-3-small"]
    embedder.ledger = FakeLedger()
    embedder.run = "test"

    def create(model, input):
        calls.append(list(input))
        return FakeResponse(input)

    embedder.client = type("Client", (), {})()
    embedder.client.embeddings = type("E", (), {"create": staticmethod(create)})()
    return embedder, calls


def test_openai_batches_respect_the_token_limit(fake_openai, monkeypatch):
    embedder, calls = fake_openai
    monkeypatch.setattr(OpenAIEmbedder, "MAX_TOKENS", 100)
    vectors = embedder.encode(["a", "bb", "ccc"], sizes=[60, 50, 10])
    assert calls == [["a"], ["bb", "ccc"]]
    assert vectors.shape == (3, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert vectors[0][0] < vectors[2][0]  # order follows the index, not the reply order


def test_every_openai_request_is_checked_and_recorded(fake_openai):
    embedder, _ = fake_openai
    embedder.encode(["x"] * 3, sizes=[5, 5, 5])
    assert len(embedder.ledger.checked) == len(embedder.ledger.recorded) == 1
    assert embedder.ledger.recorded[0]["input_tokens"] == 30
    assert embedder.ledger.recorded[0]["usd"] == pytest.approx(30 * 0.02 / 1e6)


def test_the_sample_is_the_one_e8_used():
    assert embed_eval.SAMPLE_PURPOSE == "long-context"
    assert embed_eval.SAMPLE_DOCS == 8_000
