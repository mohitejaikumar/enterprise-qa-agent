"""Gate E on the dev questions: fusion weights, then rerankers on the fused list (EVALS E13).

    uv run python -m enterprise_qa.rerank_eval fusion
    uv run --group embeddings python -m enterprise_qa.rerank_eval rerank MODEL [--depth 50]
    uv run python -m enterprise_qa.rerank_eval report

Both start from the BM25 and HNSW rankings that `stack_eval run --split dev` cached (E12), so
they measure changes on top of the chosen stack. Only dev questions are used.

- `fusion` tries weighted reciprocal rank fusion, score = w / (k + bm25 rank) + (1 - w) /
  (k + dense rank), over a grid of k and w. Picking the best of a grid on the same questions
  flatters it, so a 5-fold cross-validation picks on four folds and scores the fifth.
- `rerank` sends each question's fused top `depth` chunks to a reranker, which reads the question
  and each chunk together and scores how well the chunk answers it. The chunks below `depth`
  keep their fused order underneath. Results are saved after every question, so a stopped run
  resumes.
"""

import argparse
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from enterprise_qa import retries
from enterprise_qa.chunk_eval import DEPTH, Ranking, score_ranking
from enterprise_qa.chunking import Chunk, load_chunks
from enterprise_qa.config import ROOT, load_config
from enterprise_qa.embed_eval import SUBSET_STRATEGY, post_voyage
from enterprise_qa.retrieval_metrics import Scores, bootstrap_means, percentile
from enterprise_qa.spend import Ledger, paid_tokens
from enterprise_qa.stack_eval import load, split_questions

SPLIT = "dev"  # never the test split: these runs choose things
KS = (10, 30, 60, 100)
WEIGHTS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # weight of BM25
DEFAULT = (60, 0.5)  # plain RRF, as in E12
FOLDS = 5
CHOOSE_BY = "recall@10"
METRICS = ("recall@5", "recall@10", "recall@50", "mrr", "facts in 2000", "facts in 5000")
RERANKERS: dict[str, tuple[str, str]] = {
    "rerank-3-lite": ("voyage", "rerank-3-lite"),
    "rerank-3": ("voyage", "rerank-3"),
    "qwen3-0.6b": ("local", "Qwen/Qwen3-Reranker-0.6B"),
    "bge-v2-m3": ("local", "BAAI/bge-reranker-v2-m3"),
}
MAX_LENGTH = 1024  # tokens per question + chunk pair; chunks are at most ~420 with the title


def cache() -> Path:
    return load_config().paths.cache / "rerank"


def metrics_path(name: str) -> Path:
    return load_config().paths.cache / "metrics" / f"{name}.json"


# ---------------------------------------------------------------- scoring


class Scorer:
    """Scores rankings of one split's questions; loads chunks and gold texts once."""

    def __init__(
        self, chunks: str = SUBSET_STRATEGY, gold_from: str = "whole", split: str = SPLIT
    ) -> None:
        self.questions = split_questions(split)
        wanted = {d for q in self.questions for d in q.gold_doc_ids}
        gold = {c.doc_id: c.text for c in load_chunks(gold_from) if c.doc_id in wanted}
        self.gold = {
            q.question_id: "\n".join(gold[d] for d in q.gold_doc_ids) for q in self.questions
        }
        self.chunks: dict[str, Chunk] = {c.chunk_id: c for c in load_chunks(chunks)}

    def score(self, rankings: Mapping[str, Sequence[str]]) -> dict[str, Scores]:
        return {
            q.question_id: score_ranking(
                q, rankings[q.question_id], self.chunks, self.chunks, self.gold[q.question_id]
            )
            for q in self.questions
        }


def mean(rows: Mapping[str, Scores], metric: str, ids: Sequence[str] | None = None) -> float:
    keys = list(rows) if ids is None else ids
    return sum(rows[q][metric] for q in keys) / len(keys)


def paired(rows: Mapping[str, Scores], base: Mapping[str, Scores]) -> dict[str, dict]:
    gaps = [{m: rows[q][m] - base[q][m] for m in METRICS} for q in rows]
    return {m: e.model_dump() for m, e in bootstrap_means(gaps, 2_000, 0).items()}


def interval(d: Mapping[str, float]) -> str:
    return f"{d['mean']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"


# ---------------------------------------------------------------- fusion


def weighted_fuse(bm25: Sequence[str], dense: Sequence[str], k: int, w: float) -> list[str]:
    """Reciprocal rank fusion with BM25 weighted `w` and dense `1 - w`."""
    totals: dict[str, float] = {}
    for weight, ranking in ((w, bm25), (1 - w, dense)):
        for rank, item in enumerate(ranking, start=1):
            totals[item] = totals.get(item, 0.0) + weight / (k + rank)
    return sorted(totals, key=lambda item: (-totals[item], item))[:DEPTH]


def folds(ids: Sequence[str], n: int, seed: int) -> list[list[str]]:
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i::n] for i in range(n)]


def cross_validate(
    table: Mapping[tuple[int, float], Mapping[str, Scores]], ids: Sequence[str], seed: int
) -> tuple[dict[str, Scores], list[tuple[int, float]]]:
    """Each fold's scores come from the config that was best on the other folds."""
    held_out: dict[str, Scores] = {}
    chosen = []
    for fold in folds(ids, FOLDS, seed):
        rest = [q for q in ids if q not in set(fold)]
        best = max(table, key=lambda c: (mean(table[c], CHOOSE_BY, rest), c == DEFAULT))
        chosen.append(best)
        held_out.update({q: table[best][q] for q in fold})
    return held_out, chosen


def fusion() -> dict:
    scorer = Scorer()
    bm25, dense = load(SPLIT, "bm25"), load(SPLIT, "dense")
    table: dict[tuple[int, float], dict[str, Scores]] = {}
    for k in KS:
        for w in WEIGHTS:
            fused = {q: weighted_fuse(bm25[q].chunk_ids, dense[q].chunk_ids, k, w) for q in bm25}
            table[(k, w)] = scorer.score(fused)
    ids = [q.question_id for q in scorer.questions]
    held_out, chosen = cross_validate(table, ids, load_config().split.seed)
    base = table[DEFAULT]
    result: dict = {
        "grid": {f"k={k} w={w}": {m: mean(s, m) for m in METRICS} for (k, w), s in table.items()},
        "chosen per fold": [f"k={k} w={w}" for k, w in chosen],
        "cross-validated": {m: mean(held_out, m) for m in METRICS},
        "cross-validated minus default": paired(held_out, base),
        "default": {m: mean(base, m) for m in METRICS},
    }
    path = metrics_path("fusion")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"### recall@10 by k (rows) and BM25 weight w (columns), {len(ids)} dev questions\n")
    print(
        "| k | "
        + " | ".join(f"w={w}" for w in WEIGHTS)
        + " |\n"
        + "| --- " * (len(WEIGHTS) + 1)
        + "|"
    )
    for k in KS:
        print(
            f"| {k} | "
            + " | ".join(f"{mean(table[(k, w)], CHOOSE_BY):.3f}" for w in WEIGHTS)
            + " |"
        )
    print(f"\nchosen on the other folds: {result['chosen per fold']}")
    diff = result["cross-validated minus default"]
    for m in ("recall@10", "mrr", "facts in 5000"):
        print(f"- {m}: cross-validated {result['cross-validated'][m]:.3f}, default "
              f"{result['default'][m]:.3f}, difference {interval(diff[m])}")  # fmt: skip
    return result


# ---------------------------------------------------------------- rerankers


def reorder(fused: Sequence[str], scores: Sequence[float], depth: int) -> list[str]:
    """The top `depth` by reranker score, then the rest in fused order."""
    head = list(fused[:depth])
    if len(scores) != len(head):
        raise ValueError(f"{len(scores)} scores for {len(head)} chunks")
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    return [head[i] for i in order] + list(fused[depth:])


class VoyageReranker:
    URL = "https://api.voyageai.com/v1/rerank"
    FREE_TOKENS = 190_000_000  # of the 200M free per model, leaving room for estimates

    def __init__(self, model: str) -> None:
        import httpx
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        config = load_config()
        self.model, self.price = model, config.prices[model]
        self.ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        key = os.environ["VOYAGE_API_KEY"]
        self.client = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=60)

    def used(self) -> int:
        return self.ledger.input_tokens(self.model)

    def usd(self, tokens: int) -> float:
        return self.price.usd(paid_tokens(self.used(), tokens, self.FREE_TOKENS), 0)

    def _body(self, query: str, documents: Sequence[str]) -> dict:
        estimate = (len(query) // 3) * len(documents) + sum(len(d) // 3 for d in documents)
        self.ledger.check(self.price.provider, self.usd(2 * estimate))
        return {"query": query, "documents": list(documents), "model": self.model,
                "truncation": True}  # fmt: skip

    def _scores(self, reply: dict, n: int) -> list[float]:
        items = reply.get("data") or reply.get("results")
        tokens = (reply.get("usage") or {}).get("total_tokens") or reply.get("total_tokens")
        if items is None or tokens is None:
            raise SystemExit(f"unexpected Voyage reply: {sorted(reply)}")
        self.ledger.record(
            provider=self.price.provider, model=self.model, run="rerank-eval",
            input_tokens=tokens, output_tokens=0, usd=self.usd(tokens),
        )  # fmt: skip
        self.last_tokens = tokens
        scores = [0.0] * n
        for item in items:
            scores[item["index"]] = item["relevance_score"]
        return scores

    def __call__(self, query: str, documents: Sequence[str]) -> list[float]:
        body = self._body(query, documents)
        for attempt in range(10):
            response = self.client.post(self.URL, json=body)
            if response.status_code == 429 or response.status_code >= 500:
                wait = min(60, 2**attempt)
                retries.note("voyage", self.model, response.status_code, wait)
                time.sleep(wait)
                continue
            if response.is_error:  # the body names the problem and never holds the key
                raise SystemExit(f"Voyage {response.status_code}: {response.text[:300]}")
            return self._scores(response.json(), len(documents))
        raise SystemExit("Voyage kept refusing: too many requests or server errors")

    async def ascore(self, query: str, documents: Sequence[str], client) -> list[float]:
        """The same call without blocking, for the app; `client` is an httpx.AsyncClient."""
        body = self._body(query, documents)
        reply = await post_voyage(client, self.URL, body, self.model)
        return self._scores(reply, len(documents))


class LocalReranker:
    def __init__(self, name: str) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = CrossEncoder(name, device=device, max_length=MAX_LENGTH)
        self.last_tokens = 0

    def __call__(self, query: str, documents: Sequence[str]) -> list[float]:
        pairs = [(query, d) for d in documents]
        return [float(s) for s in self.model.predict(pairs, batch_size=10)]


def reranker(name: str) -> Callable[[str, Sequence[str]], list[float]]:
    kind, model = RERANKERS[name]
    return VoyageReranker(model) if kind == "voyage" else LocalReranker(model)


def run_path(name: str, depth: int, chunks: str = SUBSET_STRATEGY) -> Path:
    folder = cache() if chunks == SUBSET_STRATEGY else cache() / chunks
    return folder / f"{SPLIT}-{name}-top{depth}.jsonl"


def rerank(name: str, depth: int, chunk_set: str = SUBSET_STRATEGY) -> None:
    questions = split_questions(SPLIT)
    chunks = {c.chunk_id: c for c in load_chunks(chunk_set)}
    fused = load(SPLIT, "fused", chunk_set)
    path = run_path(name, depth, chunk_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(line)["question_id"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    score = reranker(name)
    warm = questions[0]
    score(warm.question, [chunks[i].titled for i in fused[warm.question_id].chunk_ids[:depth]])
    with path.open("a") as out:
        for n, q in enumerate(questions, start=1):
            if q.question_id in done:
                continue
            ids = fused[q.question_id].chunk_ids
            texts = [chunks[i].titled for i in ids[:depth]]
            start = time.perf_counter()
            scores = score(q.question, texts)
            latency = (time.perf_counter() - start) * 1000
            row = Ranking(
                question_id=q.question_id, chunk_ids=reorder(ids, scores, depth), latency_ms=latency
            )
            out.write(
                json.dumps({**row.model_dump(), "tokens": getattr(score, "last_tokens", 0)}) + "\n"
            )
            out.flush()
            if n % 50 == 0:
                print(f"{name} top{depth}: {n}/{len(questions)}", flush=True)
    print(f"{name} top{depth}: done", flush=True)


def load_run(path: Path) -> tuple[dict[str, list[str]], list[float], list[int]]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return (
        {r["question_id"]: r["chunk_ids"] for r in rows},
        [r["latency_ms"] for r in rows],
        [r.get("tokens", 0) for r in rows],
    )


def report() -> dict:
    scorer = Scorer()
    ids = [q.question_id for q in scorer.questions]
    fused_rankings = {q: r.chunk_ids for q, r in load(SPLIT, "fused").items()}
    base = scorer.score(fused_rankings)
    result: dict = {"questions": len(ids), "fused": {m: mean(base, m) for m in METRICS}, "runs": {}}
    print(f"### Rerankers on the fused list, {len(ids)} dev questions\n")
    print(
        "| run | " + " | ".join(METRICS) + " | rerank P50 ms | P95 | P99 | $ per 1,000 questions |"
    )
    print("| --- " * (len(METRICS) + 5) + "|")
    print(
        "| fused (E12) | "
        + " | ".join(f"{mean(base, m):.3f}" for m in METRICS)
        + " | - | - | - | 0 |"
    )
    by_type: dict[str, dict[str, float]] = {}
    examples: dict[str, list[str]] = {}
    for path in sorted(cache().glob(f"{SPLIT}-*-top*.jsonl")):
        name = path.stem.removeprefix(f"{SPLIT}-")
        rankings, times, tokens = load_run(path)
        if set(rankings) != set(ids):
            print(f"| {name} | incomplete: {len(rankings)} of {len(ids)} |")
            continue
        rows = scorer.score(rankings)
        model = name.rsplit("-top", 1)[0]
        kind, model_id = RERANKERS[model]
        price = load_config().prices[model_id].input if kind == "voyage" else 0.0
        per_1000 = sum(tokens) / len(tokens) * price / 1_000_000 * 1000
        lat = {p: percentile(times, p) for p in (50, 95, 99)}
        result["runs"][name] = {
            "means": {m: mean(rows, m) for m in METRICS},
            "minus fused": paired(rows, base),
            "latency_ms": lat,
            "usd per 1000": per_1000,
            "tokens per question": sum(tokens) / len(tokens),
        }
        cells = [f"{mean(rows, m):.3f}" for m in METRICS]
        cells += [f"{lat[p]:.0f}" for p in (50, 95, 99)] + [f"{per_1000:.2f}"]
        print(f"| {name} | " + " | ".join(cells) + " |")
        types: dict[str, list[float]] = {}
        for q in scorer.questions:
            types.setdefault(q.question_type, []).append(rows[q.question_id][CHOOSE_BY])
        by_type[name] = {t: sum(v) / len(v) for t, v in types.items()}
        examples[name] = failures(scorer, rankings, fused_rankings)
    print("\nminus fused (95% interval of the paired difference)\n")
    print("| run | recall@10 | mrr | facts in 5000 |\n| --- | --- | --- | --- |")
    for name, r in result["runs"].items():
        d = r["minus fused"]
        print(
            f"| {name} | "
            + " | ".join(interval(d[m]) for m in ("recall@10", "mrr", "facts in 5000"))
            + " |"
        )
    if by_type:
        names = sorted({q.question_type for q in scorer.questions})
        base_types: dict[str, list[float]] = {}
        for q in scorer.questions:
            base_types.setdefault(q.question_type, []).append(base[q.question_id][CHOOSE_BY])
        print("\nrecall@10 by question type\n")
        print(
            "| type | n | fused | "
            + " | ".join(by_type)
            + " |\n"
            + "| --- " * (len(by_type) + 3)
            + "|"
        )
        for t in names:
            n = len(base_types[t])
            cells = [f"{sum(base_types[t]) / n:.3f}"] + [f"{by_type[r][t]:.3f}" for r in by_type]
            print(f"| {t} | {n} | " + " | ".join(cells) + " |")
    print("\nfailures: a gold document in the fused top 10 that the reranker pushed out\n")
    for name, lines in examples.items():
        print(f"- {name}: {len(lines)} questions")
        for line in lines[:5]:
            print(f"  - {line}")
    result["by type"], result["failures"] = by_type, examples
    path = metrics_path("rerank")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def doc_ranks(chunk_ids: Sequence[str], chunks: Mapping[str, Chunk]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for chunk_id in chunk_ids:
        ranks.setdefault(chunks[chunk_id].doc_id, len(ranks) + 1)
    return ranks


def failures(
    scorer: Scorer, rankings: Mapping[str, Sequence[str]], fused: Mapping[str, Sequence[str]]
) -> list[str]:
    out = []
    for q in scorer.questions:
        before = doc_ranks(fused[q.question_id], scorer.chunks)
        after = doc_ranks(rankings[q.question_id], scorer.chunks)
        for d in q.gold_doc_ids:
            if before.get(d, 999) <= 10 < after.get(d, 999):
                moved = after.get(d, ">300")
                out.append(f"`{q.question_id}` ({q.question_type}): `{d}` {before[d]} -> {moved}")
    return out


def compare(variant: str, gold_from: str, model: str, depth: int) -> dict:
    """The variant chunk set against the chosen one, before and after reranking.

    Facts are counted against `gold_from`, the whole documents including any text the variant
    adds, for both rows, so text found only in the variant can count.
    """
    base_scorer = Scorer(SUBSET_STRATEGY, gold_from)
    var_scorer = Scorer(variant, gold_from)
    base_text = {c.chunk_id: c.text for c in base_scorer.chunks.values()}
    changed = {c.doc_id for c in var_scorer.chunks.values() if base_text.get(c.chunk_id) != c.text}
    questions = base_scorer.questions
    touched = [q.question_id for q in questions if set(q.gold_doc_ids) & changed]
    rows: dict[str, dict[str, Scores]] = {}
    rankings: dict[str, Mapping[str, Sequence[str]]] = {}
    for label, scorer, chunks in (
        ("chosen", base_scorer, SUBSET_STRATEGY),
        ("variant", var_scorer, variant),
    ):
        fused = {q: r.chunk_ids for q, r in load(SPLIT, "fused", chunks).items()}
        reranked, _, _ = load_run(run_path(model, depth, chunks))
        for stage, ranking in (("fused", fused), (f"{model} top{depth}", reranked)):
            rows[f"{label}, {stage}"] = scorer.score(ranking)
            rankings[f"{label}, {stage}"] = ranking
    result: dict = {
        "questions": len(questions),
        "touched": len(touched),
        "changed docs": len(changed),
        "rows": {},
    }
    for subset_name, ids in (("all", [q.question_id for q in questions]), ("touched", touched)):
        print(
            f"\n### {subset_name} dev questions ({len(ids)}), facts counted against {gold_from}\n"
        )
        print("| run | " + " | ".join(METRICS) + " |\n" + "| --- " * (len(METRICS) + 1) + "|")
        for name, r in rows.items():
            print(f"| {name} | " + " | ".join(f"{mean(r, m, ids):.3f}" for m in METRICS) + " |")
        print("\nvariant minus chosen (95% interval of the paired difference)\n")
        print("| stage | recall@10 | mrr | facts in 5000 |\n| --- | --- | --- | --- |")
        diffs = {}
        for stage in ("fused", f"{model} top{depth}"):
            var_rows = {q: rows[f"variant, {stage}"][q] for q in ids}
            base_rows = {q: rows[f"chosen, {stage}"][q] for q in ids}
            d = paired(var_rows, base_rows)
            diffs[stage] = d
            print(
                f"| {stage} | "
                + " | ".join(interval(d[m]) for m in ("recall@10", "mrr", "facts in 5000"))
                + " |"
            )
        result["rows"][subset_name] = {
            "means": {n: {m: mean(r, m, ids) for m in METRICS} for n, r in rows.items()},
            "variant minus chosen": diffs,
        }
    stage = f"{model} top{depth}"
    moves = []
    for q in questions:
        if q.question_id not in touched:
            continue
        before = doc_ranks(rankings[f"chosen, {stage}"][q.question_id], base_scorer.chunks)
        after = doc_ranks(rankings[f"variant, {stage}"][q.question_id], var_scorer.chunks)
        for doc in q.gold_doc_ids:
            if doc in changed:
                was, now = before.get(doc), after.get(doc)
                gain = (now or 999) - (was or 999)
                moves.append((gain, q.question_id, q.question_type, doc, was, now))
    moves.sort()
    print(f"\ngold documents that gained text, rank after {stage}: chosen -> variant\n")
    for label, chosen in (("most improved", moves[:5]), ("most worsened", moves[::-1][:5])):
        print(f"{label}:")
        for _, qid, qtype, doc, was, now in chosen:
            print(f"  - `{qid}` ({qtype}): `{doc}` {was} -> {now}")
    result["moves"] = [m[1:] for m in moves]
    path = metrics_path(f"compare-{variant}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description="Gate E: fusion weights and rerankers on dev")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("fusion", help="weighted RRF grid with 5-fold cross-validation")
    go = commands.add_parser("rerank", help="rerank the fused top chunks of every dev question")
    go.add_argument("model", choices=sorted(RERANKERS))
    go.add_argument("--depth", type=int, default=50)
    go.add_argument("--chunks", default=SUBSET_STRATEGY)
    commands.add_parser("report")
    cmp = commands.add_parser(
        "compare", help="a chunk set against the chosen one, fused and reranked"
    )
    cmp.add_argument("--chunks", required=True)
    cmp.add_argument("--gold", default="whole-extras", help="chunk set holding each whole document")
    cmp.add_argument("--model", default="rerank-3-lite", choices=sorted(RERANKERS))
    cmp.add_argument("--depth", type=int, default=100)
    args = cli.parse_args()
    if args.command == "fusion":
        fusion()
    elif args.command == "rerank":
        rerank(args.model, args.depth, args.chunks)
    elif args.command == "compare":
        compare(args.chunks, args.gold, args.model, args.depth)
    else:
        report()


if __name__ == "__main__":
    main()
