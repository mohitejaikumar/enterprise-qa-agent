"""Stand-ins for the paid APIs, so the app's own capacity can be load tested for $0 (Phase 4).

    QA_FAKE_APIS=1 uv run uvicorn enterprise_qa.server:app --port 8000
    QA_FAKE_APIS=rerank uv run uvicorn enterprise_qa.server:app --port 8000   # only rerank

With QA_FAKE_APIS=rerank only the reranker is a stand-in: Anthropic and Voyage embed are real
and paid as usual (real ledger, real request log), which tests Anthropic's limits and the SDK's
own cost under load without spending Voyage's free rerank tokens.

Voyage (embed, rerank) and Anthropic (S2, both answers, quotes) are replaced by clients that
wait as long as the real calls took in the E31 and E32 load tests, then return canned replies.
Everything else is real: OpenSearch, the thread pools, the event stream and the web server.
This measures where our own server stops scaling, which the real APIs would hide behind
their price and rate limits. The APIs' own limits come from their headers and docs.

The fakes never slow down under load and never refuse a request. Each wait is drawn on its
own from the recorded times, so a slow S2 and a slow answer are no longer correlated.

Nothing here touches the real spend ledger or request log: fake usage goes to
data/cache/fake/spend.jsonl and requests to data/logs/app-requests-fake.jsonl.
"""

import asyncio
import json
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from enterprise_qa.config import ROOT
from enterprise_qa.events import Done

CANDIDATES_SHARE = 162 / 1159  # S2 said "candidates" on this share of E32's questions
TWO_QUOTE_GROUPS = 0.6  # E31-E32 made about 1.6 quote calls per question
PIECE_CHARS = 5  # about the size of a streamed text piece


def request_log() -> Path:
    return ROOT / "data" / "logs" / "app-requests-fake.jsonl"


@dataclass
class Samples:
    """Recorded call times in ms, drawn from at random."""

    embed: list[float] = field(default_factory=list)
    rerank: list[float] = field(default_factory=list)
    s2: list[float] = field(default_factory=list)
    answer: list[tuple[float, float]] = field(default_factory=list)  # (first text, whole)
    quotes: list[float] = field(default_factory=list)

    @classmethod
    def from_log(cls, path: Path, prefix: str = "ramp-") -> "Samples":
        """Times from the load-test rows of the request log.

        The answer times come from the rows where S2 ran before the answer (E31, tags
        ramp-uN): there, the first text arrived ttft - retrieve - context - s2 after the answer
        call started. With A3 (ramp-a3-uN) the two overlap, so that split is lost.
        """
        out = cls()
        for line in path.read_text().splitlines():
            try:
                row = Done.model_validate_json(line)
            except ValueError:
                continue  # a line still being written
            if not row.tag.startswith(prefix) or row.error:
                continue
            ms = row.ms
            out.embed.append(ms["embed"])
            out.rerank.append(ms["rerank"])
            out.s2.append(ms["s2"])
            if "quotes" in ms:
                out.quotes.append(ms["quotes"])
            sequential = not row.tag.startswith(prefix + "a3-")
            if sequential and row.ttft_ms is not None and "answer" in ms:
                first = row.ttft_ms - ms["retrieve"] - ms["context"] - ms["s2"]
                out.answer.append((max(50.0, min(first, ms["answer"])), ms["answer"]))
        return out


class _Draw:
    def __init__(self, samples: Samples, seed: int, scale: float) -> None:
        self.samples, self.scale = samples, scale
        self.rng = random.Random(seed)
        self.lock = threading.Lock()  # one generator shared by every request thread

    def ms(self, values: Sequence):
        with self.lock:
            return self.rng.choice(values)

    def chance(self, p: float) -> bool:
        with self.lock:
            return self.rng.random() < p

    async def wait(self, ms: float) -> None:
        await asyncio.sleep(ms * self.scale / 1000)


class FakeEncoder:
    """Voyage embeddings: waits, then returns a random unit vector (k-NN still runs for real)."""

    def __init__(self, draw: _Draw, dims: int) -> None:
        self.draw, self.dims = draw, dims

    async def __call__(self, question: str) -> np.ndarray:
        await self.draw.wait(self.draw.ms(self.draw.samples.embed))
        vector = np.random.default_rng().standard_normal(self.dims)
        return (vector / np.linalg.norm(vector)).astype(np.float32)


class FakeReranker:
    """Voyage rerank: waits, then keeps the fused order."""

    def __init__(self, draw: _Draw) -> None:
        self.draw = draw

    async def __call__(self, query: str, documents: Sequence[str]) -> list[float]:
        await self.draw.wait(self.draw.ms(self.draw.samples.rerank))
        return [float(len(documents) - i) for i in range(len(documents))]


def _message(text: str, stop: str | None = "end_turn", output_tokens: int = 100):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=8000, output_tokens=output_tokens),
        stop_reason=stop,
        stop_details=None,
    )


def fake_answer(sentences: int) -> str:
    return " ".join(
        f"Fact {i} is stated in the documents [{i % 5 + 1}]." for i in range(1, sentences + 1)
    )


class FakeStream:
    def __init__(self, draw: _Draw, text: str) -> None:
        self.draw, self.text = draw, text
        self.first, self.whole = draw.ms(draw.samples.answer)
        self.pieces = [text[i : i + PIECE_CHARS] for i in range(0, len(text), PIECE_CHARS)]
        self.sent: list[str] = []
        self.text_stream = self._stream()

    async def _stream(self):
        await self.draw.wait(self.first)
        gap = max(0.0, self.whole - self.first) / max(1, len(self.pieces))
        for piece in self.pieces:
            self.sent.append(piece)
            yield piece
            await self.draw.wait(gap)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def get_final_message(self):
        return _message(self.text, output_tokens=len(self.text) // 4)

    @property
    def current_message_snapshot(self):
        return _message("".join(self.sent), stop=None, output_tokens=len(self.sent))


class FakeAnthropic:
    """S2 and quote calls come to create(), the answers to stream()."""

    def __init__(self, draw: _Draw) -> None:
        self.draw = draw
        self.messages = self

    async def create(self, **request):
        if "verdict" in json.dumps(request.get("output_config", {})):
            await self.draw.wait(self.draw.ms(self.draw.samples.s2))
            verdict = "candidates" if self.draw.chance(CANDIDATES_SHARE) else "sufficient"
            return _message(json.dumps({"verdict": verdict, "blocks": [1], "note": "fake"}))
        await self.draw.wait(self.draw.ms(self.draw.samples.quotes))
        return _message(json.dumps({"quotes": []}))

    def stream(self, **request):
        sentences = 12 if self.draw.chance(TWO_QUOTE_GROUPS) else 6  # 2 or 1 quote calls
        return FakeStream(self.draw, fake_answer(sentences))


async def load_pipeline(seed: int = 0, scale: float = 1.0):
    """The app's pipeline with the paid APIs replaced, everything else as in Pipeline.load."""
    from enterprise_qa.answering import Budget
    from enterprise_qa.chunking import load_tokenizer
    from enterprise_qa.config import load_config
    from enterprise_qa.pipeline import Pipeline
    from enterprise_qa.pipeline import request_log as real_log
    from enterprise_qa.retrieve import AsyncRetriever, Retriever
    from enterprise_qa.spend import Ledger

    samples = Samples.from_log(real_log())
    if not samples.answer:
        raise SystemExit("no E31 load-test rows (tag ramp-uN) in the request log to draw from")
    draw = _Draw(samples, seed, scale)
    base = Retriever()
    mapping = base.client.indices.get_mapping(index=base.vector)
    dims = next(iter(mapping.values()))["mappings"]["properties"]["embedding"]["dimension"]
    retriever = AsyncRetriever(base)
    retriever.embed, retriever.rerank = FakeEncoder(draw, dims), FakeReranker(draw)
    retriever.rewriter = None  # no recorded rewrite times (D34) to replay: the question alone
    config = load_config()
    settings = config.answering
    ledger = Ledger(config.paths.cache / "fake" / "spend.jsonl", {"anthropic": 1e9})
    budget = Budget(ledger, settings.model, config.prices[settings.model], run="fake")
    await retriever.search("warm up")
    load_tokenizer()
    print(f"FAKE APIS: Voyage and Anthropic are stand-ins ({len(samples.answer)} answer samples)")
    return Pipeline(retriever.search, retriever.chunks, retriever.heads, FakeAnthropic(draw),
                    settings, budget, request_log(), retriever.scope)  # fmt: skip


async def load_with_fake_rerank(seed: int = 0):
    """The real pipeline with only the reranker replaced (QA_FAKE_APIS=rerank)."""
    from enterprise_qa.pipeline import Pipeline
    from enterprise_qa.pipeline import request_log as real_log

    draw = _Draw(Samples.from_log(real_log()), seed, 1.0)
    print("FAKE RERANK: Anthropic and Voyage embed are real and paid; rerank is a stand-in")
    return await Pipeline.load(rerank=FakeReranker(draw))
