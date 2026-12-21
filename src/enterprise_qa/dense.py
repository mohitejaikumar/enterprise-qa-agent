"""Embed chunks with a local model and search them exactly, without a vector index.

Exact search scores every chunk, so a comparison of chunkings or models is not blurred by an
index that misses some neighbours.

    uv run --group embeddings python -m enterprise_qa.dense STRATEGY [--force]
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from enterprise_qa.chunking import STRATEGIES, load_chunks
from enterprise_qa.config import load_config

SAVE_EVERY = 50_000


class Embedder:
    """Unit-length vectors, so that a dot product is the cosine similarity."""

    def __init__(self, model: str, max_tokens: int | None = None, batch_size: int = 256) -> None:
        import torch  # imported here so that top_k works without the embeddings group
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        self.model = SentenceTransformer(model, device=device, model_kwargs={"dtype": dtype})
        if max_tokens:
            self.model.max_seq_length = max_tokens
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str], prefix: str = "") -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            prompt=prefix or None,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers and scores of the k most similar rows, best first."""
    scores = vectors @ query
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    best = best[np.argsort(-scores[best], kind="stable")]
    return best, scores[best]


def vectors_path(strategy: str, model: str) -> Path:
    return load_config().paths.cache / "vectors" / f"{strategy}--{model.split('/')[-1]}.npy"


def embed_strategy(strategy: str, model: str) -> np.ndarray:
    """Vectors of every chunk in file order. Finished parts are kept, so a rerun resumes."""
    out = vectors_path(strategy, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    titled = STRATEGIES[strategy].titled
    texts = [c.titled if titled else c.text for c in load_chunks(strategy)]
    embedder, parts, start = Embedder(model), [], time.perf_counter()
    for first in range(0, len(texts), SAVE_EVERY):
        part = out.with_name(f"{out.stem}.part{first}.npy")
        if not part.exists():
            vectors = embedder.encode(texts[first : first + SAVE_EVERY])
            if not np.isfinite(vectors).all():
                raise SystemExit(f"{strategy}: the model returned vectors that are not numbers")
            np.save(part, vectors)
            done, seconds = min(first + SAVE_EVERY, len(texts)), time.perf_counter() - start
            print(f"{strategy}: {done:,} of {len(texts):,} chunks, {seconds:.0f}s", flush=True)
        parts.append(part)
    vectors = np.concatenate([np.load(part) for part in parts])
    np.save(out, vectors)
    for part in parts:
        part.unlink()
    return vectors


def main() -> None:
    cli = argparse.ArgumentParser(description="embed the chunks of one strategy")
    cli.add_argument("strategy", choices=STRATEGIES)
    cli.add_argument("--force", action="store_true")
    args = cli.parse_args()
    model = load_config().chunking.model
    out = vectors_path(args.strategy, model)
    if out.exists() and not args.force:
        print(f"{out} exists, skipping")
        return
    vectors = embed_strategy(args.strategy, model)
    print(f"{args.strategy}: {vectors.shape[0]:,} vectors of {vectors.shape[1]} numbers")


if __name__ == "__main__":
    main()
