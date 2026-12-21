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


def voyage(tmp_path, monkeypatch, used_before=0):
    from enterprise_qa.embed_eval import VoyageEmbedder
    from enterprise_qa.spend import Ledger

    ledger = Ledger(tmp_path / "spend.jsonl", {"voyage": 0.0})
    if used_before:
        ledger.record(
            provider="voyage", model="voyage-4", run="x", input_tokens=used_before,
            output_tokens=0, usd=0.0,
        )  # fmt: skip
    embedder = VoyageEmbedder.__new__(VoyageEmbedder)
    embedder.model = MODELS["voyage-4"]
    embedder.price = embed_eval.load_config().prices["voyage-4"]
    embedder.ledger = ledger
    sent = []

    def post(texts, input_type):
        sent.append((list(texts), input_type))
        data = [{"index": i, "embedding": [1.0, float(i)]} for i in range(len(texts))]
        return {"data": data[::-1], "usage": {"total_tokens": 7 * len(texts)}}

    embedder.post = post
    return embedder, sent


def test_voyage_within_free_tokens_costs_nothing(tmp_path, monkeypatch):
    embedder, sent = voyage(tmp_path, monkeypatch)
    vectors = embedder.encode(["a", "b"], input_type="query")
    assert sent == [(["a", "b"], "query")]
    assert vectors.shape == (2, 2) and vectors[0][1] == 0
    assert embedder.ledger.spent("voyage") == 0
    assert embedder.used() == 14


def test_voyage_refuses_once_free_tokens_run_out(tmp_path, monkeypatch):
    from enterprise_qa.spend import SpendCapExceeded

    embedder, sent = voyage(tmp_path, monkeypatch, used_before=embedder_free())
    with pytest.raises(SpendCapExceeded):
        embedder.encode(["a"], sizes=[10])
    assert sent == []


def embedder_free():
    from enterprise_qa.embed_eval import VoyageEmbedder

    return VoyageEmbedder.FREE_TOKENS


def test_embed_chunks_resumes_from_saved_parts(tmp_path):
    from enterprise_qa.chunking import Chunk

    chunks = [
        Chunk(chunk_id=f"d#{i}", doc_id="d", title="T", text=f"text {i}", tokens=3)
        for i in range(5)
    ]
    calls = []

    class Encoder:
        def encode(self, texts):
            calls.append(len(texts))
            return np.ones((len(texts), 2), dtype=np.float32)

    out = tmp_path / "v.npy"
    np.save(tmp_path / "v.part0.npy", np.zeros((2, 2), dtype=np.float32))  # already done
    vectors = embed_eval.embed_chunks(MODELS["bge-small"], Encoder(), chunks, out, 2)
    assert calls == [2, 1]  # the saved first part is not embedded again
    assert vectors.shape == (5, 2) and vectors[:2].sum() == 0
    assert out.exists() and not list(tmp_path.glob("*.part*"))
    assert embed_eval.embed_chunks(MODELS["bge-small"], Encoder(), chunks, out, 2).shape == (5, 2)
    assert calls == [2, 1]
