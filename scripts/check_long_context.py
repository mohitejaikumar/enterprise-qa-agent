"""Is a whole document as one vector as good as chunks, when the model can read all of it?

bge-small reads 512 tokens, less than half of a typical document here, so it cannot answer this.
Qwen3-Embedding-0.6B reads a whole document but is about 17 times slower, so this uses a sample:
every dev gold document plus others from the 50K subset. Scores are higher than on 50K documents
because there is less to confuse the search. Compare rows with each other, not with other tables.

    uv run --group embeddings python scripts/check_long_context.py [--docs 8000]
"""

import argparse
import time

import numpy as np

from enterprise_qa.chunk_eval import DEPTH, dev_questions, distinct, score_ranking
from enterprise_qa.chunking import load_chunks
from enterprise_qa.config import load_config
from enterprise_qa.dense import Embedder, top_k, vectors_path
from enterprise_qa.eval_sets import _pick, load_subset
from enterprise_qa.retrieval_metrics import bootstrap_means

LONG_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
SAVE_EVERY = 1_000
METRICS = ("recall@5", "recall@10", "mrr", "facts in 2000", "facts in 5000")


def long_vectors(strategy: str, texts: list[str], docs: int, batch_size: int) -> np.ndarray:
    out = vectors_path(f"{strategy}-{docs}docs", LONG_MODEL)
    if out.exists():
        return np.load(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    embedder = Embedder(LONG_MODEL, max_tokens=8192, batch_size=batch_size)
    parts, start = [], time.perf_counter()
    for first in range(0, len(texts), SAVE_EVERY):
        part = out.with_name(f"{out.stem}.part{first}.npy")
        if not part.exists():
            np.save(part, embedder.encode(texts[first : first + SAVE_EVERY]))
            done, seconds = min(first + SAVE_EVERY, len(texts)), time.perf_counter() - start
            print(f"{strategy}: {done:,} of {len(texts):,}, {seconds:.0f}s", flush=True)
        parts.append(part)
    vectors = np.concatenate([np.load(part) for part in parts])
    if not np.isfinite(vectors).all():
        raise SystemExit(f"{strategy}: the model returned vectors that are not numbers")
    np.save(out, vectors)
    for part in parts:
        part.unlink()
    return vectors


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--docs", type=int, default=8_000)
    args = cli.parse_args()
    config, questions = load_config(), dev_questions()
    gold = {d for q in questions for d in q.gold_doc_ids}
    others = _pick(
        load_subset() - gold, args.docs - len(gold), seed=config.split.seed, purpose="long-context"
    )
    sample = gold | set(others)
    texts = [q.question for q in questions]
    short = Embedder(config.chunking.model).encode(texts, config.chunking.query_prefix)
    long = Embedder(LONG_MODEL).encode(texts, QUERY_PREFIX)

    whole = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in gold}
    rows, scores = [], {}
    for strategy, batch_size in (("whole", 4), ("blocks-400", 16)):
        everything = load_chunks(strategy)
        keep = [i for i, c in enumerate(everything) if c.doc_id in sample]
        chunks = [everything[i] for i in keep]
        by_id = {c.chunk_id: c for c in chunks}
        searches = {
            "bge-small (512 tokens)": (
                np.load(vectors_path(strategy, config.chunking.model))[keep],
                short,
            ),
            "Qwen3 0.6B (8,192 tokens)": (
                long_vectors(strategy, [c.titled for c in chunks], args.docs, batch_size),
                long,
            ),
        }
        for model, (vectors, queries) in searches.items():
            scores[model, strategy] = [
                score_ranking(
                    q,
                    distinct(chunks[row].chunk_id for row in top_k(vectors, query, DEPTH)[0]),
                    by_id,
                    by_id,
                    "\n".join(whole[d] for d in q.gold_doc_ids),
                )
                for q, query in zip(questions, queries, strict=True)
            ]
            means = bootstrap_means(scores[model, strategy], 2_000, 0)
            rows.append([model, strategy, *(f"{means[m].mean:.3f}" for m in METRICS)])

    print(f"\n{len(sample):,} documents, {len(questions)} dev questions\n")
    print("| model | chunking | " + " | ".join(METRICS) + " |")
    print("| --- " * (len(METRICS) + 2) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print("\nwhole minus blocks-400, 95% interval of the paired difference\n")
    for model in dict.fromkeys(model for model, _ in scores):
        pairs = zip(scores[model, "whole"], scores[model, "blocks-400"], strict=True)
        gaps = bootstrap_means([{m: a[m] - b[m] for m in METRICS} for a, b in pairs], 2_000, 0)
        for m in METRICS:
            print(f"{model}, {m}: {gaps[m].mean:+.3f} ({gaps[m].low:+.3f} to {gaps[m].high:+.3f})")


if __name__ == "__main__":
    main()
