"""Compare embedding models on a sample of the subset, each on two chunk sizes.

The sample is every dev gold document plus others from the 50K subset, 8,000 in all, the same
documents as EVALS E8. It is easier to search than 50K documents, so its scores are only for
comparing the rows of one table.

    uv run --group embeddings python -m enterprise_qa.embed_eval run MODEL... [--strategies ...]
    uv run --group embeddings python -m enterprise_qa.embed_eval report
    uv run --group embeddings python -m enterprise_qa.embed_eval subset MODEL

`subset` embeds every chunk of the 50K subset with the chosen model, searches it for the dev
questions and compares it with the chunking comparison's bge-small (EVALS E7).

Vectors are cached per model, chunking and sample, so a rerun costs nothing.
"""

import argparse
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from enterprise_qa import retries
from enterprise_qa.chunk_eval import (
    DEPTH,
    Ranking,
    dev_questions,
    fuse,
    index_chunks,
    load_rankings,
    ranking_path,
    save,
    score_ranking,
    score_strategy,
)
from enterprise_qa.chunking import STRATEGIES, Chunk, load_chunks
from enterprise_qa.config import load_config
from enterprise_qa.eval_sets import _pick, load_subset
from enterprise_qa.retrieval_metrics import Scores, bootstrap_means, percentile
from enterprise_qa.schemas import Question
from enterprise_qa.spend import Ledger

SAMPLE_DOCS = 8_000
SAMPLE_PURPOSE = "long-context"  # the name E8 drew it under; changing it changes the sample
STRATEGY_CHOICES = ("blocks-400", "blocks-800")
SAVE_EVERY = 1_000  # chunks per cached part
SUBSET_STRATEGY = "blocks-400"  # D20
SUBSET_SAVE_EVERY = 10_000
QWEN_QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query"
METRICS = ("recall@5", "recall@10", "mrr", "facts in 2000", "facts in 5000")


@dataclass(frozen=True)
class Model:
    provider: Literal["local", "openai", "voyage"]
    name: str
    query_prefix: str = ""
    max_tokens: int = 8192
    batch_size: int = 16  # chunks per local batch


MODELS = {
    "bge-small": Model(
        "local", "BAAI/bge-small-en-v1.5",
        "Represent this sentence for searching relevant passages: ", 512, 256,
    ),
    "qwen3-0.6b": Model("local", "Qwen/Qwen3-Embedding-0.6B", f"{QWEN_QUERY}\nQuery:"),
    "harrier-0.6b": Model("local", "microsoft/harrier-oss-v1-0.6b", f"{QWEN_QUERY}\nQuery: "),
    "openai-3-small": Model("openai", "text-embedding-3-small"),
    "voyage-4-lite": Model("voyage", "voyage-4-lite"),
    "voyage-4": Model("voyage", "voyage-4"),
}  # fmt: skip


def sample_doc_ids(questions: Sequence[Question]) -> set[str]:
    gold = {d for q in questions for d in q.gold_doc_ids}
    seed = load_config().split.seed
    others = _pick(load_subset() - gold, SAMPLE_DOCS - len(gold), seed=seed, purpose=SAMPLE_PURPOSE)
    return gold | set(others)


def vectors_path(strategy: str, model: Model) -> Path:
    name = f"{strategy}-{SAMPLE_DOCS}docs--{model.name.split('/')[-1]}.npy"
    return load_config().paths.cache / "vectors" / name


class OpenAIEmbedder:
    """Batches under the API's per-request limits; every request is checked against the cap."""

    MAX_INPUTS = 2_048
    MAX_TOKENS = 200_000  # the API allows 300,000; our counts come from another tokenizer

    def __init__(self, model: Model) -> None:
        import openai

        config = load_config()
        self.model, self.client = model, openai.OpenAI(max_retries=8, timeout=120)
        self.price = config.prices[model.name]
        self.ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        self.run = "embed-eval"

    def encode(self, texts: Sequence[str], sizes: Sequence[int] | None = None) -> np.ndarray:
        sizes = sizes or [len(t) // 3 for t in texts]
        out: list[list[float]] = []
        start = 0
        while start < len(texts):
            end, used = start, 0
            while end < len(texts) and end - start < self.MAX_INPUTS:
                if used and used + sizes[end] > self.MAX_TOKENS:
                    break
                used += sizes[end]
                end += 1
            self.ledger.check(self.price.provider, self.price.usd(2 * used, 0))
            response = self.client.embeddings.create(model=self.model.name, input=texts[start:end])
            tokens = response.usage.total_tokens
            self.ledger.record(
                provider=self.price.provider, model=self.model.name, run=self.run,
                input_tokens=tokens, output_tokens=0, usd=self.price.usd(tokens, 0),
            )  # fmt: skip
            out += [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
            start = end
        vectors = np.asarray(out, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class VoyageEmbedder:
    """Voyage's embeddings API, used only within its free tokens.

    The ledger caps Voyage at $0. Tokens up to FREE_TOKENS per model are recorded as costing
    nothing; past that a request is priced and the cap refuses it.
    """

    URL = "https://api.voyageai.com/v1/embeddings"
    MAX_INPUTS = 1_000
    MAX_TOKENS = 100_000  # the API allows 320,000 for voyage-4; our counts are estimates
    FREE_TOKENS = 190_000_000  # of the 200M free, leaving room for estimates being low

    def __init__(self, model: Model) -> None:
        import httpx

        config = load_config()
        self.model, self.price = model, config.prices[model.name]
        self.ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        key = os.environ["VOYAGE_API_KEY"]
        self.client = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120)

    def used(self) -> int:
        return self.ledger.input_tokens(self.model.name)

    def usd(self, tokens: int) -> float:
        paid = max(0, self.used() + tokens - self.FREE_TOKENS)
        return self.price.usd(paid, 0)

    def post(self, texts: Sequence[str], input_type: str) -> dict:
        body = {"input": list(texts), "model": self.model.name, "input_type": input_type}
        for attempt in range(10):
            response = self.client.post(self.URL, json=body)
            if response.status_code == 429 or response.status_code >= 500:
                wait = min(60, 2**attempt)
                retries.note("voyage", self.model.name, response.status_code, wait)
                time.sleep(wait)
                continue
            if response.is_error:  # the body names the problem and never holds the key
                raise SystemExit(f"Voyage {response.status_code}: {response.text[:300]}")
            return response.json()
        raise SystemExit("Voyage kept refusing: too many requests or server errors")

    async def aencode_query(self, text: str, client) -> np.ndarray:
        """One query vector without blocking, for the app; `client` is an httpx.AsyncClient."""
        self.ledger.check(self.price.provider, self.usd(2 * (len(text) // 3)))
        body = {"input": [text], "model": self.model.name, "input_type": "query"}
        reply = await post_voyage(client, self.URL, body, self.model.name)
        tokens = reply["usage"]["total_tokens"]
        self.ledger.record(
            provider=self.price.provider, model=self.model.name, run="embed-eval",
            input_tokens=tokens, output_tokens=0, usd=self.usd(tokens),
        )  # fmt: skip
        vector = np.asarray(reply["data"][0]["embedding"], dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def encode(
        self, texts: Sequence[str], sizes: Sequence[int] | None = None, input_type: str = "document"
    ) -> np.ndarray:
        sizes = sizes or [len(t) // 3 for t in texts]
        out: list[list[float]] = []
        start = 0
        while start < len(texts):
            end, used = start, 0
            while end < len(texts) and end - start < self.MAX_INPUTS:
                if used and used + sizes[end] > self.MAX_TOKENS:
                    break
                used += sizes[end]
                end += 1
            self.ledger.check(self.price.provider, self.usd(2 * used))
            reply = self.post(texts[start:end], input_type)
            tokens = reply["usage"]["total_tokens"]
            self.ledger.record(
                provider=self.price.provider, model=self.model.name, run="embed-eval",
                input_tokens=tokens, output_tokens=0, usd=self.usd(tokens),
            )  # fmt: skip
            out += [item["embedding"] for item in sorted(reply["data"], key=lambda d: d["index"])]
            start = end
        vectors = np.asarray(out, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


async def post_voyage(client, url: str, body: dict, model: str) -> dict:
    """POST to Voyage without blocking, retrying refusals as the blocking clients do."""
    import asyncio

    for attempt in range(10):
        response = await client.post(url, json=body)
        if response.status_code == 429 or response.status_code >= 500:
            wait = min(60, 2**attempt)
            retries.note("voyage", model, response.status_code, wait)
            await asyncio.sleep(wait)
            continue
        if response.is_error:  # the body names the problem and never holds the key
            raise RuntimeError(f"Voyage {response.status_code}: {response.text[:300]}")
        return response.json()
    raise RuntimeError("Voyage kept refusing: too many requests or server errors")


def embedder(model: Model):
    if model.provider == "openai":
        return OpenAIEmbedder(model)
    if model.provider == "voyage":
        return VoyageEmbedder(model)
    from enterprise_qa.dense import Embedder

    return Embedder(model.name, model.max_tokens, model.batch_size)


def encode_queries(model: Model, encoder, texts: Sequence[str]) -> np.ndarray:
    if model.provider == "openai":
        return encoder.encode(texts)
    if model.provider == "voyage":
        return encoder.encode(texts, input_type="query")
    return encoder.encode(texts, model.query_prefix)


def chunk_vectors(model: Model, encoder, strategy: str, chunks: Sequence[Chunk]) -> np.ndarray:
    """Vectors of the sample's chunks, embedding only the parts not yet cached."""
    return embed_chunks(model, encoder, chunks, vectors_path(strategy, model), SAVE_EVERY)


def embed_chunks(
    model: Model, encoder, chunks: Sequence[Chunk], out: Path, save_every: int
) -> np.ndarray:
    """Vectors of the chunks in order, cached in parts so an interrupted run resumes."""
    if out.exists():
        return np.load(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    texts = [c.titled for c in chunks]
    parts, start, tokens = [], time.perf_counter(), 0
    for first in range(0, len(texts), save_every):
        part = out.with_name(f"{out.stem}.part{first}.npy")
        batch = slice(first, first + save_every)
        if not part.exists():
            if model.provider in ("openai", "voyage"):
                vectors = encoder.encode(texts[batch], [c.tokens + 20 for c in chunks[batch]])
            else:
                vectors = encoder.encode(texts[batch])
            if not np.isfinite(vectors).all():
                raise SystemExit(f"{model.name}: vectors that are not numbers")
            np.save(part, vectors)
            tokens += sum(c.tokens for c in chunks[batch])
            seconds = time.perf_counter() - start
            done = min(first + save_every, len(texts))
            print(
                f"{out.stem}: {done:,} of {len(texts):,} chunks, {seconds:.0f}s, "
                f"{tokens / seconds:,.0f} tokens/s",
                flush=True,
            )
        parts.append(part)
    vectors = np.concatenate([np.load(part) for part in parts])
    np.save(out, vectors)
    for part in parts:
        part.unlink()
    return vectors


def sample_chunks(strategy: str, sample: set[str]) -> list[Chunk]:
    return [c for c in load_chunks(strategy) if c.doc_id in sample]


def bm25_rankings(strategy: str, chunks: Sequence[Chunk], questions: Sequence[Question]):
    """Keyword rankings over the sample's chunks only, cached as JSON."""
    path = load_config().paths.cache / "retrieval" / "sample" / f"{strategy}-bm25.json"
    if path.exists():
        return json.loads(path.read_text())
    from enterprise_qa.bm25 import connect, search_body

    client = connect()
    index = index_chunks(client, f"sample-{strategy}", chunks, STRATEGIES[strategy].titled)
    rankings = {
        q.question_id: [
            hit["_id"]
            for hit in client.search(index=index, body=search_body(q.question, DEPTH))["hits"][
                "hits"
            ]
        ]
        for q in questions
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rankings))
    return rankings


def query_latency(model: Model, encoder, questions: Sequence[Question]) -> dict[str, float]:
    """Time to embed one question at a time, as a live search would, after a warm-up."""
    texts = [q.question for q in questions[:60]]
    encode_queries(model, encoder, texts[:10])
    times = []
    for text in texts[10:]:
        start = time.perf_counter()
        encode_queries(model, encoder, [text])
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95)}


def results_path(model: str) -> Path:
    """One file per model, so that runs of different models can go on at the same time."""
    return load_config().paths.cache / "metrics" / "embedders-sample" / f"{model}.json"


def load_results() -> dict:
    results: dict = {}
    for path in sorted((load_config().paths.cache / "metrics" / "embedders-sample").glob("*.json")):
        results.update(json.loads(path.read_text()))
    return results


def run(model_names: Sequence[str], strategies: Sequence[str]) -> None:
    questions = dev_questions()
    sample = sample_doc_ids(questions)
    whole = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in sample}
    for name in model_names:
        model = MODELS[name]
        path = results_path(name)
        results = json.loads(path.read_text()) if path.exists() else {}
        encoder = embedder(model)
        queries = encode_queries(model, encoder, [q.question for q in questions])
        for strategy in strategies:
            chunks = sample_chunks(strategy, sample)
            by_id = {c.chunk_id: c for c in chunks}
            vectors = chunk_vectors(model, encoder, strategy, chunks)
            keyword = bm25_rankings(strategy, chunks, questions)
            scores: dict[str, list[Scores]] = {"dense": [], "fused": []}
            for q, query in zip(questions, queries, strict=True):
                rows = np.argsort(-(vectors @ query), kind="stable")[:DEPTH]
                dense = [chunks[row].chunk_id for row in rows]
                gold = "\n".join(whole[d] for d in q.gold_doc_ids)
                for search, ids in (
                    ("dense", dense),
                    ("fused", fuse([dense, keyword[q.question_id]])),
                ):
                    scores[search].append(score_ranking(q, ids[:DEPTH], by_id, by_id, gold))
            results[f"{name} {strategy}"] = {
                "model": name, "strategy": strategy, "chunks": len(chunks),
                "dims": int(vectors.shape[1]),
                "per_question": {s: v for s, v in scores.items()},
            }  # fmt: skip
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results))
            print(f"{name} {strategy}: scored", flush=True)
        results[f"{name} latency"] = query_latency(model, encoder, questions)
        path.write_text(json.dumps(results))


def report() -> None:
    results = load_results()
    runs = {k: v for k, v in results.items() if not k.endswith(" latency")}
    for search in ("dense", "fused"):
        print(f"\n### {search}, {SAMPLE_DOCS:,} documents, 282 dev questions\n")
        print("| model | chunking | chunks | " + " | ".join(METRICS) + " |")
        print("| --- " * (len(METRICS) + 3) + "|")
        for r in runs.values():
            means = bootstrap_means(r["per_question"][search], 2_000, 0)
            cells = [f"{means[m].mean:.3f}" for m in METRICS]
            print(
                f"| {r['model']} | {r['strategy']} | {r['chunks']:,} | " + " | ".join(cells) + " |"
            )
        print("\nblocks-800 minus blocks-400, 95% interval of the paired difference\n")
        for model in dict.fromkeys(r["model"] for r in runs.values()):
            pair = [runs.get(f"{model} blocks-800"), runs.get(f"{model} blocks-400")]
            if None in pair:
                continue
            gaps = [
                {m: a[m] - b[m] for m in METRICS}
                for a, b in zip(
                    pair[0]["per_question"][search], pair[1]["per_question"][search], strict=True
                )
            ]
            est = bootstrap_means(gaps, 2_000, 0)
            cells = [
                f"{m} {est[m].mean:+.3f} ({est[m].low:+.3f} to {est[m].high:+.3f})"
                for m in ("recall@10", "facts in 5000")
            ]
            print(f"- {model}: " + "; ".join(cells))
    print(
        "\n### One question embedded at a time\n\n| model | P50 ms | P95 ms |\n| --- | --- | --- |"
    )
    for key, v in results.items():
        if key.endswith(" latency"):
            print(f"| {key.removesuffix(' latency')} | {v['p50_ms']:.0f} | {v['p95_ms']:.0f} |")


def subset_vectors_path(model: Model) -> Path:
    name = f"{SUBSET_STRATEGY}--{model.name.split('/')[-1]}.npy"
    return load_config().paths.cache / "vectors" / name


def strategy_vectors(strategy: str) -> np.ndarray:
    """Vectors of another chunk set of the subset, with the configured model.

    Chunks whose id and text match the chosen chunks reuse their vectors; only the rest are
    embedded, so a variant that changes a few thousand chunks costs a few thousand.
    """
    from dotenv import load_dotenv

    from enterprise_qa.config import ROOT

    model = MODELS[load_config().embedding.model]
    out = subset_vectors_path(model).with_name(f"{strategy}--{model.name}.npy")
    if out.exists():
        return np.load(out)
    base = load_chunks(SUBSET_STRATEGY)
    base_vectors = np.load(subset_vectors_path(model))
    known = {c.chunk_id: (c.text, row) for row, c in enumerate(base)}
    chunks = load_chunks(strategy)
    rows = [known.get(c.chunk_id, ("", -1)) for c in chunks]
    reuse = [row if text == c.text else -1 for (text, row), c in zip(rows, chunks, strict=True)]
    missing = [c for c, row in zip(chunks, reuse, strict=True) if row < 0]
    print(f"{strategy}: reusing {len(chunks) - len(missing):,} vectors, embedding {len(missing):,}")
    load_dotenv(ROOT / ".env")
    fresh = embed_chunks(
        model, embedder(model), missing, out.with_name(f"{out.stem}.new.npy"), SUBSET_SAVE_EVERY
    )
    vectors = np.empty((len(chunks), base_vectors.shape[1]), dtype=np.float32)
    fresh_rows = iter(range(len(missing)))
    for i, row in enumerate(reuse):
        vectors[i] = base_vectors[row] if row >= 0 else fresh[next(fresh_rows)]
    np.save(out, vectors)
    return vectors


def subset_search(name: str) -> None:
    """Embed the 50K subset's chunks and rank them for every dev question, timing the search."""
    from enterprise_qa.dense import top_k

    model = MODELS[name]
    chunks = load_chunks(SUBSET_STRATEGY)
    encoder = embedder(model)
    vectors = embed_chunks(model, encoder, chunks, subset_vectors_path(model), SUBSET_SAVE_EVERY)
    if len(vectors) != len(chunks):
        raise SystemExit(f"{len(vectors):,} vectors for {len(chunks):,} chunks")
    questions = dev_questions()
    queries = encode_queries(model, encoder, [q.question for q in questions])
    rankings = []
    for q, query in zip(questions, queries, strict=True):
        start = time.perf_counter()
        rows, _ = top_k(vectors, query, DEPTH)
        latency = (time.perf_counter() - start) * 1000
        ids = [chunks[row].chunk_id for row in rows]
        rankings.append(Ranking(question_id=q.question_id, chunk_ids=ids, latency_ms=latency))
    save(ranking_path(f"{SUBSET_STRATEGY}--{name}", "dense"), rankings)


def subset_report(name: str) -> dict:
    """The model's dense and fused search against bge-small's on the same chunks (E7)."""
    questions = dev_questions()
    base = score_strategy(SUBSET_STRATEGY, questions)  # bm25, dense and fused with bge-small
    wanted = {d for q in questions for d in q.gold_doc_ids}
    gold = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in wanted}
    by_id = {c.chunk_id: c for c in load_chunks(SUBSET_STRATEGY)}
    keyword = load_rankings(SUBSET_STRATEGY, "bm25")
    dense = load_rankings(f"{SUBSET_STRATEGY}--{name}", "dense")
    ours: dict[str, dict[str, Scores]] = {"dense": {}, "fused": {}}
    for q in questions:
        text = "\n".join(gold[d] for d in q.gold_doc_ids)
        ids = dense[q.question_id].chunk_ids
        ours["dense"][q.question_id] = score_ranking(q, ids, by_id, by_id, text)
        fused = fuse([ids, keyword[q.question_id].chunk_ids])[:DEPTH]
        ours["fused"][q.question_id] = score_ranking(q, fused, by_id, by_id, text)
    rows = {
        "bm25": base["bm25"], "bge-small dense": base["dense"], "bge-small fused": base["fused"],
        f"{name} dense": ours["dense"], f"{name} fused": ours["fused"],
    }  # fmt: skip
    metrics = ("recall@5", "recall@10", "recall@50", "mrr", "facts in 2000", "facts in 5000")
    print(f"### {len(questions)} dev questions, 50K documents, {SUBSET_STRATEGY}\n")
    print("| search | " + " | ".join(metrics) + " |\n" + "| --- " * (len(metrics) + 1) + "|")
    means = {}
    for label, scores in rows.items():
        est = bootstrap_means(list(scores.values()), 2_000, 0)
        means[label] = {m: est[m].mean for m in metrics}
        print(f"| {label} | " + " | ".join(f"{means[label][m]:.3f}" for m in metrics) + " |")
    print(f"\n{name} minus bge-small, 95% interval of the paired difference\n")
    differences = {}
    for search in ("dense", "fused"):
        gaps = [{m: ours[search][q][m] - base[search][q][m] for m in metrics} for q in ours[search]]
        est = bootstrap_means(gaps, 2_000, 0)
        differences[search] = {m: est[m].model_dump() for m in metrics}
        cells = [
            f"{m} {est[m].mean:+.3f} ({est[m].low:+.3f} to {est[m].high:+.3f})"
            for m in ("recall@10", "facts in 5000")
        ]
        print(f"- {search}: " + "; ".join(cells))
    types = sorted({q.question_type for q in questions})
    print("\nrecall@10 by question type\n")
    print("| search | " + " | ".join(types) + " |\n" + "| --- " * (len(types) + 1) + "|")
    by_type = {}
    for label, scores in rows.items():
        by_type[label] = {
            t: float(np.mean([scores[q.question_id]["recall@10"] for q in questions
                              if q.question_type == t]))
            for t in types
        }  # fmt: skip
        print(f"| {label} | " + " | ".join(f"{by_type[label][t]:.3f}" for t in types) + " |")
    times = [r.latency_ms or 0.0 for r in dense.values()]
    search_ms = {"p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95)}
    print(
        f"\nExact search over {len(by_id):,} vectors: P50 {search_ms['p50_ms']:.0f} ms, "
        f"P95 {search_ms['p95_ms']:.0f} ms (question embedding not included)"
    )
    misses = [q for q in questions if ours["fused"][q.question_id]["recall@10"] == 0]
    print(f"\nFused misses (no gold document in the top 10): {len(misses)}")
    for q in misses[:8]:
        print(f"- {q.question_id} ({q.question_type}): {q.question[:110]}")
    result = {
        "model": name, "strategy": SUBSET_STRATEGY, "questions": len(questions),
        "means": means, "differences from bge-small": differences,
        "recall@10 by type": by_type, "search": search_ms,
        "fused misses": [q.question_id for q in misses],
    }  # fmt: skip
    path = load_config().paths.cache / "metrics" / "embedders-subset" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="compare embedding models on a sample")
    commands = cli.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("models", nargs="+", choices=MODELS)
    go.add_argument(
        "--strategies", nargs="+", choices=STRATEGY_CHOICES, default=list(STRATEGY_CHOICES)
    )
    commands.add_parser("report")
    subset = commands.add_parser("subset", help="embed and search the 50K subset with one model")
    subset.add_argument("model", choices=MODELS)
    args = cli.parse_args()
    names = args.models if args.command == "run" else [getattr(args, "model", "bge-small")]
    if any(MODELS[m].provider != "local" for m in names):
        from dotenv import load_dotenv

        from enterprise_qa.config import ROOT

        load_dotenv(ROOT / ".env")
    if args.command == "run":
        run(args.models, args.strategies)
    elif args.command == "subset":
        if not ranking_path(f"{SUBSET_STRATEGY}--{args.model}", "dense").exists():
            subset_search(args.model)
        subset_report(args.model)
    else:
        report()


if __name__ == "__main__":
    main()
