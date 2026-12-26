"""Ablation tables with paired bootstrap intervals, built only from cached per-question results.

    uv run python scripts/ablation_table.py [--resamples 10000] [--seed 0] [--refresh]

Costs $0: no API is called and no answer or verdict is made. It reads
- retrieval rankings: data/cache/{stack,rerank,metadata,retrieve,retrieval}/ (E1, E7, E12-E17),
- answers and the judge's cached verdicts: data/cache/answers/, data/cache/judgements/calls/,
  reassembled with `judge.assemble`, which only reads the cache (E5, E6, E17-E30),
- the server's request log: data/logs/app-requests.jsonl (E31, E32).

Per-question scores go to data/cache/metrics/ablation-*.json, so a rerun only formats tables;
`--refresh` scores again. Every interval is a 95% percentile bootstrap over questions. A delta
is paired: both rows are scored on the same resampled questions, so question difficulty
cancels. Pooled metrics (faithfulness, citation precision and recall) are resampled as a ratio
of sums, the way the judge reports them. Latency percentiles come from different requests, so
their differences are resampled unpaired.

Dev rows choose things; test rows are the end-of-phase runs (E6, E12, E16, E30), shown only as
totals, and nothing here is chosen on them.
"""

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from enterprise_qa import judge
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.meta_eval import load_rankings as load_meta_rankings
from enterprise_qa.rerank_eval import Scorer
from enterprise_qa.rerank_eval import load_run as load_rerank_run
from enterprise_qa.retrieval_metrics import score as score_docs
from enterprise_qa.stack_eval import load as load_stack

Pair = tuple[float, float]  # (points, out of) for one question; a mean metric has out of = 1
Rankings = Mapping[str, Sequence[str]]

JUDGE = "gpt-6-luna"
GOLD_TEXT = "whole-extras"  # one yardstick for "facts in 5,000" on every retrieval row
RETRIEVAL_METRICS = ("recall@10", "mrr", "facts in 5000")
ANSWER_METRICS = (
    "correctness",
    "completeness",
    "faithfulness",
    "citation_precision",
    "citation_recall",
)
POOLED = {"faithfulness", "citation_precision", "citation_recall"}
ERROR_ALLOWANCE = 0.02  # a metric is shown when at most 2% of answers lack a verdict
CONFOUND_DEPTH = 50  # the full-corpus BM25 run (E1) kept 50 documents per question
CACHE_VERSION = 2  # raise when the stored per-question rows change shape


def root() -> Path:
    return load_config().paths.cache


def metrics_dir() -> Path:
    return root() / "metrics"


# ---------------------------------------------------------------- bootstrap


class Interval(BaseModel):
    mean: float
    low: float
    high: float


class Bootstrap:
    """Percentile bootstrap over questions, the same resampled questions for every comparison
    of the same size, so all rows of one table share their resamples."""

    def __init__(self, resamples: int, seed: int) -> None:
        if resamples < 1:
            raise ValueError("resamples must be at least 1")
        self.resamples, self.seed = resamples, seed
        self._picks: dict[int, np.ndarray] = {}

    def picks(self, n: int) -> np.ndarray:
        if n not in self._picks:
            rng = np.random.default_rng([self.seed, n])
            self._picks[n] = rng.integers(0, n, size=(self.resamples, n))
        return self._picks[n]

    def _ratios(self, rows: Sequence[Pair]) -> tuple[float, np.ndarray]:
        points = np.array([p for p, _ in rows], dtype=float)
        out_of = np.array([d for _, d in rows], dtype=float)
        idx = self.picks(len(rows))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratios = points[idx].sum(axis=1) / out_of[idx].sum(axis=1)
        total = out_of.sum()
        return (math.fsum(points) / total if total else math.nan), ratios

    def one(self, rows: Sequence[Pair]) -> Interval:
        mean, ratios = self._ratios(rows)
        return _interval(mean, ratios)

    def paired(self, a: Sequence[Pair], b: Sequence[Pair]) -> Interval:
        """A minus B on the same questions, in the same order."""
        if len(a) != len(b):
            raise ValueError("paired rows must cover the same questions")
        mean_a, ratios_a = self._ratios(a)
        mean_b, ratios_b = self._ratios(b)
        return _interval(mean_a - mean_b, ratios_a - ratios_b)

    def unpaired_percentile(
        self, a: Sequence[float], b: Sequence[float], percent: float
    ) -> Interval:
        """Percentile of A minus percentile of B, each resampled on its own (different requests)."""
        values = []
        for sample, salt in ((np.asarray(a, dtype=float), 1), (np.asarray(b, dtype=float), 2)):
            rng = np.random.default_rng([self.seed, len(sample), salt])
            idx = rng.integers(0, len(sample), size=(self.resamples, len(sample)))
            values.append(np.percentile(sample[idx], percent, axis=1))
        mean = float(np.percentile(a, percent) - np.percentile(b, percent))
        return _interval(mean, values[0] - values[1])


def _interval(mean: float, draws: np.ndarray) -> Interval:
    finite = draws[np.isfinite(draws)]
    if not finite.size or math.isnan(mean):
        return Interval(mean=mean, low=math.nan, high=math.nan)
    low, high = np.percentile(finite, [2.5, 97.5])
    return Interval(mean=mean, low=float(low), high=float(high))


# ---------------------------------------------------------------- caching


def fingerprint(paths: Iterable[Path]) -> list[list[Any]]:
    """Size and modification time of every input, so a changed cache file forces a rescore."""
    out = []
    for path in sorted(set(paths)):
        stat = path.stat() if path.exists() else None
        out.append([str(path.relative_to(root().parent.parent)), *(
            (stat.st_size, stat.st_mtime_ns) if stat else (None, None)
        )])  # fmt: skip
    return out


def cached(name: str, inputs: Iterable[Path], build: Callable[[], Any], refresh: bool) -> Any:
    path = metrics_dir() / f"ablation-{name}.json"
    prints = [[CACHE_VERSION], *fingerprint(inputs)]
    if path.exists() and not refresh:
        stored = json.loads(path.read_text())
        if stored.get("inputs") == prints:
            return stored["data"]
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"inputs": prints, "data": data}) + "\n")
    return data


# ---------------------------------------------------------------- retrieval


@dataclass(frozen=True)
class RetrievalRun:
    key: str
    short: str  # how other rows name this one
    label: str
    source: str
    chunks: str  # chunk set the ranking's ids come from
    paths: tuple[Path, ...]  # cached inputs, for the fingerprint
    load: Callable[[], Rankings]
    base: str | None = None  # the row this one is compared with


def retrieval_runs(split: str) -> list[RetrievalRun]:
    """Rows in table order. Dev has every step; test has only the end-of-phase runs."""
    stack, rerank, meta = root() / "stack", root() / "rerank", root() / "metadata"
    extras = "blocks-400-extras"
    final_path = meta / f"{split}-bm25+rerank-rerank-3-lite-top100.jsonl"
    fallback_path = meta / f"{split}-fused.jsonl"
    served_path = root() / "retrieve" / f"{split}.jsonl"
    bm25_path, dense_path = stack / f"{split}-bm25.jsonl", stack / f"{split}-dense.jsonl"

    def chunk_ids(rows: Mapping[str, Any]) -> dict[str, list[str]]:
        return {q: list(r.chunk_ids) for q, r in rows.items()}

    def reranked(path: Path) -> Callable[[], Rankings]:
        return lambda: load_rerank_run(path)[0]

    def served() -> Rankings:
        rows = [json.loads(line) for line in served_path.read_text().splitlines() if line.strip()]
        return {r["question_id"]: r["chunk_ids"] for r in rows}

    def run(key: str, short: str, label: str, source: str, chunks: str,
            paths: Sequence[Path], load: Callable[[], Rankings],
            base: str | None = None) -> RetrievalRun:  # fmt: skip
        return RetrievalRun(key, short, label, source, chunks, tuple(paths), load, base)

    runs = [
        run("bm25", "BM25", "BM25, `blocks-400`", "E12", "blocks-400", [bm25_path],
            lambda: chunk_ids(load_stack(split, "bm25"))),
        run("dense", "vectors", "Vectors alone (voyage-4-lite, HNSW fp16)", "E12",
            "blocks-400", [dense_path], lambda: chunk_ids(load_stack(split, "dense")), "bm25"),
        run("fused", "fused", "BM25 + vectors, plain RRF (k=60)", "E12", "blocks-400",
            [bm25_path, dense_path], lambda: chunk_ids(load_stack(split, "fused")), "bm25"),
    ]  # fmt: skip
    if split == "dev":
        top100 = rerank / "dev-rerank-3-lite-top100.jsonl"
        top50 = rerank / "dev-rerank-3-lite-top50.jsonl"
        extras100 = rerank / extras / "dev-rerank-3-lite-top100.jsonl"
        header = meta / "dev-bm25-rerank-3-lite-top100.jsonl"
        runs += [
            run("rerank100", "+ rerank", "+ rerank-3-lite on the fused top 100", "E13",
                "blocks-400", [top100], reranked(top100), "fused"),
            run("extras", "+ extras", "+ extra fields searched (`blocks-400-extras`)", "E14",
                extras, [extras100], reranked(extras100), "rerank100"),
            run("header_bm25", "+ header in BM25", "+ metadata header in BM25", "E15", extras,
                [header], reranked(header), "extras"),
            run("final", "final", "+ header in the reranker too (**final stack**)", "E15",
                extras, [final_path], reranked(final_path), "header_bm25"),
            run("rerank50", "top 50", "Side: rerank the top 50 instead of 100", "E13",
                "blocks-400", [top50], reranked(top50), "rerank100"),
            run("fallback", "fallback", "Side: final stack with the reranker off (fallback)",
                "E15", extras, [fallback_path], lambda: load_meta_rankings(fallback_path),
                "final"),
        ]  # fmt: skip
    else:
        runs += [
            run("fallback", "fallback",
                "+ extra fields + header in BM25, no rerank (= the fallback)", "E16", extras,
                [fallback_path], lambda: load_meta_rankings(fallback_path), "fused"),
            run("final", "final", "+ rerank-3-lite top 100, header in it (**final stack**)",
                "E16", extras, [final_path], reranked(final_path), "fallback"),
        ]  # fmt: skip
    runs.append(
        run("served", "served", "Side: final stack through `retrieve.py`, one at a time",
            "E17" if split == "dev" else "E30", extras, [served_path], served, "final")
    )  # fmt: skip
    return runs


def score_retrieval(split: str) -> dict[str, dict[str, dict[str, float]]]:
    """Per-question scores of every run of one split; questions with gold documents only."""
    scorers: dict[str, Scorer] = {}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for run in retrieval_runs(split):
        if run.chunks not in scorers:
            scorers[run.chunks] = Scorer(run.chunks, GOLD_TEXT, split)
        scorer = scorers[run.chunks]
        rankings = run.load()
        rows = scorer.score({q.question_id: rankings[q.question_id] for q in scorer.questions})
        out[run.key] = {
            q: {m: v for m, v in s.items() if m in ("recall@5", *RETRIEVAL_METRICS)}
            for q, s in rows.items()
        }
    return out


def retrieval_table(
    split: str, scores: Mapping[str, Mapping[str, Mapping[str, float]]], boot: Bootstrap
) -> str:
    runs = {r.key: r for r in retrieval_runs(split)}
    ids = sorted(next(iter(scores.values())))
    head = ["Config", "n"]
    for m in RETRIEVAL_METRICS:
        head += [_metric_label(m), "Δ (95% paired)"]
    head += ["Compared with", "Source"]
    rows = []
    for key, run in runs.items():
        cells = [run.label, str(len(ids))]
        for m in RETRIEVAL_METRICS:
            mine = [(scores[key][q][m], 1.0) for q in ids]
            cells.append(f"{boot.one(mine).mean:.3f}")
            if run.base:
                theirs = [(scores[run.base][q][m], 1.0) for q in ids]
                cells.append(_delta(boot.paired(mine, theirs)))
            else:
                cells.append("–")
        cells += [runs[run.base].short if run.base else "–", run.source]
        rows.append(cells)
    total = ["**Total: final minus BM25**", str(len(ids))]
    for m in RETRIEVAL_METRICS:
        final = [(scores["final"][q][m], 1.0) for q in ids]
        bm25 = [(scores["bm25"][q][m], 1.0) for q in ids]
        total += ["", _delta(boot.paired(final, bm25))]
    rows.append([*total, "BM25", "E12 → " + runs["final"].source])
    return _table(head, rows)


# ---------------------------------------------------------------- answers


@dataclass(frozen=True)
class AnswerRun:
    key: str
    label: str
    source: str
    split: str
    stem: str  # answers file stem in data/cache/answers
    context_stem: str | None = None  # whose context-recall run gives chunk-level refusals


E17 = "dev-dev-claude-haiku-5-5-low-b5000-d5544e4f9a"
HIDDEN_R1 = "dev-hiddenall-dev-claude-haiku-5-5-low-b5000-012d4223e6"
HIDDEN_R2 = "dev-hiddenall-r2-dev-claude-haiku-5-5-low-b5000-012d4223e6"
TEST = "test-test-claude-haiku-5-5-low-b5000-6319b37e38"

ANSWER_RUNS = [
    AnswerRun("E5", "BM25 top 5 whole documents, full corpus (E5 prompt)", "E5", "dev",
              "bm25-full-dev-claude-haiku-5-5-low-k5-daeffcb63c"),
    AnswerRun("E17", "Phase 2 chunks, 5,000 tokens, 50K subset, same prompt and model",
              "E17", "dev", E17),
    AnswerRun("AD", "+ quotes attached after the answer (A+D, D27)", "E21", "dev",
              f"{E17}-attach", E17),
    AnswerRun("S2", "+ S2 check and candidates route (D29)", "E28", "dev",
              f"{E17}-candidates", E17),
    *[AnswerRun(f"r{i}", f"E17 rerun {i}, nothing changed", "E25", "dev",
                f"dev-r{i}-dev-claude-haiku-5-5-low-b5000-d5544e4f9a") for i in range(2, 6)],
    AnswerRun("B", "B: quotes written with the answer", "E18", "dev",
              "dev-dev-claude-haiku-5-5-low-b5000-quotes-df439b7e0a"),
    AnswerRun("B2", "B2: quotes + completeness rule", "E19", "dev",
              "dev-dev-claude-haiku-5-5-low-b5000-quotes-full-1ba32b756b"),
    AnswerRun("B3", "B3: quotes + leave to infer", "E20", "dev",
              "dev-dev-claude-haiku-5-5-low-b5000-quotes-infer-deb949b25b"),
    AnswerRun("B2M", "B2 at effort medium", "E20", "dev",
              "dev-dev-claude-haiku-5-5-medium-b5000-quotes-full-e2c63f3974"),
    AnswerRun("C", "C-drop: LLM verifier removes sentences", "E18", "dev",
              f"{E17}-verify-drop"),
    AnswerRun("V", "V: conditions verifier, hard veto", "E26", "dev", f"{E17}-conditions",
              E17),
    AnswerRun("S", "S: sufficiency check, hard veto", "E27", "dev", f"{E17}-sufficiency", E17),
    AnswerRun("S2all", "S2 with all four routes", "E28", "dev", f"{E17}-routed",
              f"{E17}-routed"),
    AnswerRun("M", "M: answer at effort medium", "E26", "dev",
              "dev-dev-claude-haiku-5-5-medium-b5000-8e0d8f9d16"),
    AnswerRun("H1", "Hidden evidence r1, E17 prompt", "E26", "dev", HIDDEN_R1),
    AnswerRun("H2", "Hidden evidence r2, E17 prompt", "E26", "dev", HIDDEN_R2),
    AnswerRun("H1S2", "Hidden r1 + S2 candidates (D29)", "E28", "dev", f"{HIDDEN_R1}-candidates"),
    AnswerRun("H2S2", "Hidden r2 + S2 candidates (D29)", "E28", "dev", f"{HIDDEN_R2}-candidates"),
    AnswerRun("H1V", "Hidden r1 + V", "E26", "dev", f"{HIDDEN_R1}-conditions"),
    AnswerRun("H2V", "Hidden r2 + V", "E26", "dev", f"{HIDDEN_R2}-conditions"),
    AnswerRun("H1S", "Hidden r1 + S", "E27", "dev", f"{HIDDEN_R1}-sufficiency"),
    AnswerRun("H2S", "Hidden r2 + S", "E27", "dev", f"{HIDDEN_R2}-sufficiency"),
    AnswerRun("H1all", "Hidden r1 + S2 all four routes", "E28", "dev", f"{HIDDEN_R1}-routed"),
    AnswerRun("H2all", "Hidden r2 + S2 all four routes", "E28", "dev", f"{HIDDEN_R2}-routed"),
    AnswerRun("HM", "Hidden, effort medium", "E26", "dev",
              "dev-hiddenall-dev-claude-haiku-5-5-medium-b5000-0613137d27"),
    AnswerRun("E6", "BM25 top 5 whole documents, full corpus", "E6", "test",
              "bm25-full-test-claude-haiku-5-5-low-k5-daeffcb63c"),
    AnswerRun("E30plain", "Phase 2 chunks, plain answer (no S2 route)", "E30", "test", TEST),
    AnswerRun("E30", "Final pipeline: chunks + S2 candidates + A+D quotes", "E30", "test",
              f"{TEST}-candidates-attach"),
]  # fmt: skip


def answer_inputs() -> list[Path]:
    paths = []
    for run in ANSWER_RUNS:
        paths.append(root() / "answers" / f"{run.stem}.jsonl")
        ctx = judge.context_recall_path(
            root() / "judgements", run.context_stem or run.stem, run.split, JUDGE
        )
        paths.append(ctx)
        paths.append(root() / "judgements" / f"{run.stem}-{run.split}-{JUDGE}.jsonl")
    return paths


def score_answers() -> dict[str, Any]:
    """Reassemble every run's verdicts from the judge's cache (no calls), one row a question.

    Some judgement files were overwritten by narrower later runs (E17's file holds correctness
    only since E28), so the cache is the complete record.
    """
    questions = {q.question_id: q for q in load_questions()}
    cache = judge.Cache(root() / "judgements")
    split_ids = judge.load_split()
    out: dict[str, Any] = {}
    for run in ANSWER_RUNS:
        path = root() / "answers" / f"{run.stem}.jsonl"
        answers = judge.load_answers(path, run.split)
        judged = [judge.assemble(a, questions[a.question_id], JUDGE, cache) for a in answers]
        ctx = judge.context_recall_path(cache.directory, run.context_stem or run.stem,
                                        run.split, JUDGE)  # fmt: skip
        judge.add_facts_in_context(judged, ctx)
        hidden = run.key.startswith("H")
        wanted = [q for q in split_ids[run.split] if not hidden or questions[q].gold_doc_ids]
        by_id = {j.question_id: j for j in judged}
        rows = {}
        for qid in wanted:
            j = by_id.get(qid)
            rows[qid] = {
                "type": questions[qid].question_type,
                "outcome": (j.outcome if j else "missing"),
                "correct": (j.correct if j else False),
                "gold_in_context": j.gold_in_context if j else None,
                "facts_in_context": j.facts_in_context if j else None,
                "scores": dict(j.scores) if j else {},
                "errors": sorted({k.split()[0] for k in j.errors}) if j else [],
            }
        quotes = _quote_stats(answers, by_id)
        out[run.key] = {"rows": rows, "answered": len(answers), "quotes": quotes}
    return out


def _quote_stats(answers: Sequence[Any], judged: Mapping[str, Any]) -> dict[str, int]:
    """What the reader sees: claims (by the judge) with a citation, and cited (sentence, chunk)
    pairs with a quote that is word for word in that chunk. Abstentions are left out."""
    stats = Counter[str]()
    for a in answers:
        if a.abstained:
            continue
        verdicts = {s.id: s.verdict for s in judged[a.question_id].sentences}
        chunks = {c.chunk_id: c.text for c in a.context}
        for i, sentence in enumerate(a.sentences, start=1):
            stats["sentences"] += 1
            stats["cited"] += bool(sentence.citations)
            if verdicts.get(f"S{i}") in judge.CLAIMS:
                stats["claims"] += 1
                stats["claims_cited"] += bool(sentence.citations)
            by_chunk: dict[str, bool] = {}
            for c in sentence.citations:
                ok = bool(c.quote and c.quote.strip() and c.quote in chunks.get(c.chunk_id, ""))
                by_chunk[c.chunk_id] = by_chunk.get(c.chunk_id, False) or ok
            stats["pairs"] += len(by_chunk)
            stats["verified"] += sum(by_chunk.values())
    return dict(stats)


def metric_pairs(run: Mapping[str, Any], metric: str, ids: Sequence[str]) -> list[Pair] | None:
    """Per-question (points, out of), or None when too many answers lack this verdict."""
    rows = run["rows"]
    missing_verdict = 0
    pairs: list[Pair] = []
    for q in ids:
        row = rows[q]
        if metric == "correctness":
            pairs.append((1.0 if row["correct"] else 0.0, 1.0))
            continue
        found = row["scores"].get(metric)
        if found is not None:
            pairs.append((float(found[0]), float(found[1])))
        elif row["outcome"] == "missing":
            pairs.append((0.0, 0.0 if metric in POOLED else 1.0))  # no answer: counted wrong
        elif metric in POOLED and row["outcome"] in ("marker", "empty"):
            pairs.append((0.0, 0.0))  # an abstention has no sentences to check
        else:
            missing_verdict += 1  # a failed judge call: left out, as the judge does
            pairs.append((0.0, 0.0))
    return None if missing_verdict > ERROR_ALLOWANCE * len(ids) else pairs


def indicator(
    run: Mapping[str, Any], ids: Sequence[str], test: Callable[[dict], bool]
) -> list[Pair]:
    return [(1.0 if test(run["rows"][q]) else 0.0, 1.0) for q in ids]


def refused(row: Mapping[str, Any]) -> bool:
    return row["outcome"] in ("marker", "declined")


def wrong_full(row: Mapping[str, Any]) -> bool:
    return row["outcome"] == "full" and not row["correct"]


def answers_table(
    data: Mapping[str, Any],
    ladder: Sequence[tuple[str, str | None]],
    boot: Bootstrap,
    totals: Sequence[tuple[str, str, str]] = (),
) -> str:
    runs = {r.key: r for r in ANSWER_RUNS}
    head = ["Config", "n"]
    for m in ANSWER_METRICS:
        head += [_metric_label(m), "Δ (95% paired)"]
    head += ["Source"]
    rows = []
    for key, base in ladder:
        run = runs[key]
        ids = sorted(data[key]["rows"])
        cells = [run.label, str(len(ids))]
        for m in ANSWER_METRICS:
            mine = metric_pairs(data[key], m, ids)
            if key == "AD" and m in ("correctness", "completeness"):
                mine = metric_pairs(data["E17"], m, ids)  # same text as E17, so E17's verdicts
            if mine is None:
                cells += ["not judged", ""]
                continue
            cells.append(f"{boot.one(mine).mean:.3f}")
            theirs = metric_pairs(data[base], m, ids) if base else None
            if base == "E17" and key == "AD" and m in ("correctness", "completeness"):
                cells.append("+0.000 (same text)")
            elif theirs is not None:
                cells.append(_delta(boot.paired(mine, theirs)))
            else:
                cells.append("–")
        cells.append(run.source)
        rows.append(cells)
    for key, base, label in totals:
        ids = sorted(data[key]["rows"])
        cells = [f"**{label}**", str(len(ids))]
        for m in ANSWER_METRICS:
            mine, theirs = metric_pairs(data[key], m, ids), metric_pairs(data[base], m, ids)
            ok = mine is not None and theirs is not None
            cells += ["", _delta(boot.paired(mine, theirs)) if mine and theirs and ok else "–"]
        cells.append(f"{runs[base].source} → {runs[key].source}")
        rows.append(cells)
    return _table(head, rows)


def refusals_table(
    data: Mapping[str, Any], ladder: Sequence[tuple[str, str | None]], boot: Bootstrap
) -> str:
    runs = {r.key: r for r in ANSWER_RUNS}
    head = ["Config", "Refused, answerable", "Δ rate (95% paired)",
            "False refusals, chunk level", "Unanswerable answered wrongly", "Source"]  # fmt: skip
    rows = []
    for key, base in ladder:
        run, rows_ = runs[key], data[key]["rows"]
        answerable = sorted(q for q, r in rows_.items() if r["type"] != judge.UNANSWERABLE)
        unanswerable = [q for q, r in rows_.items() if r["type"] == judge.UNANSWERABLE]
        if any(rows_[q]["outcome"] is None for q in answerable):
            rows.append([run.label, "not judged", "", "", "", run.source])
            continue
        mine = indicator(data[key], answerable, refused)
        delta = "–"
        if base:
            delta = _delta(boot.paired(mine, indicator(data[base], answerable, refused)), 1)
        chunk = [rows_[q]["facts_in_context"] for q in answerable if refused(rows_[q])]
        chunk_cell = (
            f"{sum(c is True for c in chunk)}" if any(c is not None for c in chunk) else "n/a"
        )
        wrong = sum(not rows_[q]["correct"] for q in unanswerable)
        rows.append([
            run.label, f"{int(sum(p for p, _ in mine))} / {len(answerable)}", delta,
            chunk_cell, f"{wrong} / {len(unanswerable)}", run.source,
        ])  # fmt: skip
    return _table(head, rows)


def hidden_table(data: Mapping[str, Any], boot: Bootstrap) -> str:
    head = ["Config", "n", "Wrong full answers", "Δ (95% paired)", "Refused", "Source"]
    ladder = [
        ("H1", None), ("H1S2", "H1"), ("H1V", "H1"), ("H1S", "H1"), ("H1all", "H1"),
        ("HM", "H1"), ("H2", "H1"), ("H2S2", "H2"), ("H2V", "H2"), ("H2S", "H2"),
        ("H2all", "H2"),
    ]  # fmt: skip
    runs = {r.key: r for r in ANSWER_RUNS}
    rows = []
    for key, base in ladder:
        ids = sorted(data[key]["rows"])
        mine = indicator(data[key], ids, wrong_full)
        count = int(sum(p for p, _ in mine))
        delta = (
            _delta(boot.paired(mine, indicator(data[base], ids, wrong_full)), 1) if base else "–"
        )
        refused_n = sum(refused(data[key]["rows"][q]) for q in ids)
        label = runs[key].label + (" (rerun: noise check)" if key == "H2" else "")
        rows.append([label, str(len(ids)), f"{count} ({count / len(ids):.1%})", delta,
                     str(refused_n), runs[key].source])  # fmt: skip
    return _table(head, rows)


def rejected_table(data: Mapping[str, Any], boot: Bootstrap) -> str:
    """Alternatives tried against E17 on the same dev questions, with rerun noise for scale."""
    head = ["Variant vs E17", "Correctness", "Δ (95% paired)", "Completeness", "Δ (95% paired)",
            "Faithfulness", "Citation recall", "Source"]  # fmt: skip
    runs = {r.key: r for r in ANSWER_RUNS}
    ids = sorted(data["E17"]["rows"])
    rows = []
    for key in ("r2", "r3", "r4", "r5", "B", "B2", "B3", "B2M", "C", "V", "S", "S2all", "M", "S2"):
        cells = [runs[key].label]
        for m in ("correctness", "completeness"):
            mine = metric_pairs(data[key], m, ids)
            if mine is None:
                cells += ["not judged", ""]
                continue
            base = metric_pairs(data["E17"], m, ids)
            assert base is not None
            cells += [f"{boot.one(mine).mean:.3f}", _delta(boot.paired(mine, base))]
        for m in ("faithfulness", "citation_recall"):
            mine = metric_pairs(data[key], m, ids)
            cells.append(f"{boot.one(mine).mean:.3f}" if mine else "not judged")
        cells.append(runs[key].source)
        rows.append(cells)
    return _table(head, rows)


def rerun_spread(data: Mapping[str, Any], boot: Bootstrap) -> str:
    ids = sorted(data["E17"]["rows"])
    keys = ("E17", "r2", "r3", "r4", "r5")
    values = {k: metric_pairs(data[k], "correctness", ids) for k in keys}
    means = {k: boot.one(v).mean for k, v in values.items() if v}
    high, low = max(means, key=means.__getitem__), min(means, key=means.__getitem__)
    d = boot.paired(values[high] or [], values[low] or [])
    return (
        "Five runs of the unchanged E17 system (E25): correctness "
        + ", ".join(f"{means[k]:.3f}" for k in keys)
        + f". Highest minus lowest ({high} − {low}): {_delta(d)}."
    )


# ---------------------------------------------------------------- corpus confound


def confound(
    data: Mapping[str, Any], retrieval: Mapping[str, Any], boot: Bootstrap
) -> dict[str, Any]:
    """BM25 whole documents on the full corpus (E1) against the same on the 50K subset (E7),
    on the same dev questions, and what that predicts for E5's answers."""
    questions = {q.question_id: q for q in load_questions()}
    full = _doc_rankings(root() / "retrieval" / "bm25-full.jsonl")
    subset = {
        q: list(dict.fromkeys(c.split("#")[0] for c in ids))
        for q, ids in _chunk_rankings(root() / "retrieval" / "chunks" / "whole-bm25.jsonl").items()
    }
    ids = sorted(q for q in subset if questions[q].gold_doc_ids)
    metrics = ("recall@5", "recall@10", "mrr")
    scored = {
        name: {q: score_docs(r[q][:CONFOUND_DEPTH], questions[q].gold_doc_ids, (5, 10))
               for q in ids}
        for name, r in (("full", full), ("subset", subset))
    }  # fmt: skip
    table = {}
    for m in metrics:
        a = [(scored["subset"][q][m], 1.0) for q in ids]
        b = [(scored["full"][q][m], 1.0) for q in ids]
        table[m] = {"full": boot.one(b).mean, "subset": boot.one(a).mean,
                    "delta": boot.paired(a, b).model_dump()}  # fmt: skip
    final = {q: retrieval["dev"]["final"][q] for q in ids}
    for m in ("recall@10", "mrr"):
        a = [(final[q][m], 1.0) for q in ids]
        b = [(scored["subset"][q][m], 1.0) for q in ids]
        table[m]["final"] = boot.one(a).mean
        table[m]["final_minus_subset"] = boot.paired(a, b).model_dump()

    def bucket(ranking: Sequence[str], gold: Sequence[str]) -> str:
        found = len(set(ranking[:5]) & set(gold))
        return "all" if found == len(set(gold)) else "some" if found else "none"

    e5 = data["E5"]["rows"]
    b_full = {q: bucket(full[q], questions[q].gold_doc_ids) for q in ids}
    b_sub = {q: bucket(subset[q], questions[q].gold_doc_ids) for q in ids}
    rates = {}
    for b in ("all", "some", "none"):
        group = [q for q in ids if b_full[q] == b]
        rates[b] = (sum(bool(e5[q]["correct"]) for q in group) / len(group), len(group))
    moves = Counter((b_full[q], b_sub[q]) for q in ids)
    all_ids = sorted(e5)
    actual = [(1.0 if e5[q]["correct"] else 0.0, 1.0) for q in all_ids]
    projected = []
    for q in all_ids:
        if q in b_sub and b_sub[q] != b_full[q]:
            projected.append((rates[b_sub[q]][0], 1.0))
        else:
            projected.append(actual[len(projected)])
    e17 = metric_pairs(data["E17"], "correctness", all_ids)
    assert e17 is not None
    return {
        "n": len(ids),
        "n_answers": len(all_ids),
        "retrieval": table,
        "rates": rates,
        "moves": {f"{a}->{b}": n for (a, b), n in sorted(moves.items())},
        "e5": boot.one(actual).mean,
        "projected": boot.one(projected).mean,
        "e17": boot.one(e17).mean,
        "corpus_part": boot.paired(projected, actual).model_dump(),
        "rest_part": boot.paired(e17, projected).model_dump(),
        "total": boot.paired(e17, actual).model_dump(),
        "context_all_gold": {
            "e5_full_top5": sum(b_full[q] == "all" for q in ids),
            "subset_top5": sum(b_sub[q] == "all" for q in ids),
            "e17_context": sum(data["E17"]["rows"][q]["gold_in_context"] is True for q in ids),
        },
    }


def confound_text(c: Mapping[str, Any]) -> str:
    r = c["retrieval"]
    lines = [
        f"BM25 over whole documents (title + text, standard analyzer, default BM25), "
        f"{c['n']} dev questions with gold documents, top {CONFOUND_DEPTH}:",
        "",
        _table(
            [
                "Metric",
                "Full corpus, 512K (E1)",
                "50K subset (E7)",
                "Δ subset − full (95%)",
                "Final stack, subset (E15)",
                "Δ final − subset BM25 (95%)",
            ],
            [
                [
                    _metric_label(m),
                    f"{r[m]['full']:.3f}",
                    f"{r[m]['subset']:.3f}",
                    _delta(Interval(**r[m]["delta"])),
                    f"{r[m]['final']:.3f}" if "final" in r[m] else "–",
                    _delta(Interval(**r[m]["final_minus_subset"])) if "final" in r[m] else "–",
                ]
                for m in ("recall@5", "recall@10", "mrr")
            ],
        ),  # fmt: skip
        "",
        "All gold documents in what the model reads: "
        f"E5 context (full-corpus BM25 top 5) {c['context_all_gold']['e5_full_top5']}, "
        f"subset BM25 top 5 {c['context_all_gold']['subset_top5']}, "
        f"E17 context (final stack, 5,000 tokens) {c['context_all_gold']['e17_context']} "
        f"of {c['n']}.",
        "",
        "E5 correctness by what its search found: "
        + ", ".join(f"{b} {rate:.3f} (n={n})" for b, (rate, n) in c["rates"].items())
        + ". Bucket moves, full → subset: "
        + ", ".join(f"{k} {v}" for k, v in c["moves"].items())
        + ".",
        "",
        _table(
            ["Answers, dev (n=300)", "Correctness", "Δ vs previous row (95% paired)"],
            [
                ["E5, full corpus (measured)", f"{c['e5']:.3f}", "–"],
                [
                    "E5 on the subset (projected, not measured)",
                    f"{c['projected']:.3f}",
                    _delta(Interval(**c["corpus_part"])),
                ],
                [
                    "E17, final chunks on the subset (measured)",
                    f"{c['e17']:.3f}",
                    _delta(Interval(**c["rest_part"])),
                ],
                ["Total E5 → E17", "", _delta(Interval(**c["total"]))],
            ],
        ),  # fmt: skip
    ]
    return "\n".join(lines)


def _doc_rankings(path: Path) -> dict[str, list[str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["question_id"]: r["doc_ids"] for r in rows}


def _chunk_rankings(path: Path) -> dict[str, list[str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["question_id"]: r["chunk_ids"] for r in rows}


# ---------------------------------------------------------------- latency


def request_log() -> Path:
    return root().parent / "logs" / "app-requests.jsonl"


def ttft_by_tag() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for line in request_log().read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "done" and not row.get("error") and row.get("ttft_ms") is not None:
            out.setdefault(row.get("tag", ""), []).append(float(row["ttft_ms"]) / 1000)
    return out


def latency_text(times: Mapping[str, Sequence[float]], boot: Bootstrap) -> str:
    head = ["Users (server log)", "n before / after A3", "ttft P50 before → after",
            "Δ P50 (95%)", "ttft P99 before → after", "Δ P99 (95%)"]  # fmt: skip
    rows = []
    groups = [(str(u), [f"ramp-u{u}"], [f"ramp-a3-u{u}"]) for u in (1, 2, 4, 8, 12)]
    groups.append(("1-12 pooled", [f"ramp-u{u}" for u in (1, 2, 4, 8, 12)],
                   [f"ramp-a3-u{u}" for u in (1, 2, 4, 8, 12)]))  # fmt: skip
    for label, before_tags, after_tags in groups:
        before = [t for tag in before_tags for t in times.get(tag, [])]
        after = [t for tag in after_tags for t in times.get(tag, [])]
        if not before or not after:
            continue
        cells = [label, f"{len(before)} / {len(after)}"]
        for p in (50, 99):
            d = boot.unpaired_percentile(after, before, p)
            cells += [f"{np.percentile(before, p):.1f} → {np.percentile(after, p):.1f} s",
                      f"{d.mean:+.1f} s ({d.low:+.1f} to {d.high:+.1f})"]  # fmt: skip
        rows.append(cells)
    return _table(head, rows)


# ---------------------------------------------------------------- formatting


def _metric_label(metric: str) -> str:
    return {
        "recall@5": "Recall@5", "recall@10": "Recall@10", "mrr": "MRR",
        "facts in 5000": "Facts in 5,000", "correctness": "Correctness",
        "completeness": "Completeness", "faithfulness": "Faithfulness",
        "citation_precision": "Citation precision", "citation_recall": "Citation recall",
    }.get(metric, metric)  # fmt: skip


def _delta(d: Interval, scale_digits: int = 3) -> str:
    if scale_digits == 1:  # a rate shown in points
        return f"{d.mean * 100:+.1f} pts ({d.low * 100:+.1f} to {d.high * 100:+.1f})"
    return f"{d.mean:+.3f} ({d.low:+.3f} to {d.high:+.3f})"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def quotes_text(data: Mapping[str, Any]) -> str:
    def share(a: int, b: int) -> str:
        return f"{a} / {b} ({a / b:.1%})" if b else "–"

    rows = []
    for key in ("E5", "E17", "AD", "E6", "E30"):
        s = Counter(data[key]["quotes"])
        rows.append([
            next(f"{r.label} ({r.split})" for r in ANSWER_RUNS if r.key == key),
            share(s["cited"], s["sentences"]), share(s["claims_cited"], s["claims"]),
            share(s["verified"], s["pairs"]),
        ])  # fmt: skip
    head = ["Answers", "Sentences with a citation", "Claims with a citation",
            "Cited (sentence, chunk) pairs with a word-for-word quote"]  # fmt: skip
    return _table(head, rows)


# ---------------------------------------------------------------- main


def build(resamples: int, seed: int, refresh: bool) -> str:
    boot = Bootstrap(resamples, seed)
    retrieval = {
        split: cached(f"retrieval-{split}", [p for r in retrieval_runs(split) for p in r.paths],
                      lambda split=split: score_retrieval(split), refresh)
        for split in ("dev", "test")
    }  # fmt: skip
    answers = cached("answers", answer_inputs(), score_answers, refresh)
    dev_ladder = [("E5", None), ("E17", "E5"), ("AD", "E17"), ("S2", "E17")]
    test_ladder = [("E6", None), ("E30plain", "E6"), ("E30", "E30plain")]
    c = confound(answers, retrieval, boot)
    sections = [
        f"Bootstrap: {resamples:,} resamples of questions, seed {seed}, 95% percentile "
        "intervals; Δ is paired against the row named.",
        "## 1. Retrieval, dev",
        retrieval_table("dev", retrieval["dev"], boot),
        "## 1b. Retrieval, test (end-of-phase runs only)",
        retrieval_table("test", retrieval["test"], boot),
        "## 2. Answers, dev",
        answers_table(answers, dev_ladder, boot, [("AD", "E5", "Total: E17 + quotes minus E5")]),
        refusals_table(answers, dev_ladder, boot),
        rerun_spread(answers, boot),
        "## 2b. Answers, test (end-of-phase runs only)",
        answers_table(answers, test_ladder, boot, [("E30", "E6", "Total: final minus E6")]),
        refusals_table(answers, test_ladder, boot),
        "## 2c. Hidden evidence, dev (282 questions with their gold documents removed)",
        hidden_table(answers, boot),
        "## 2d. Alternatives tried against E17, dev, same 300 questions",
        rejected_table(answers, boot),
        "## 2e. Citations and quotes in the answer text",
        quotes_text(answers),
        "## 3. Corpus confound",
        confound_text(c),
        "## 4. Time to first token before and after A3 (server log, real APIs)",
        latency_text(ttft_by_tag(), boot),
    ]
    return "\n\n".join(sections) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="ablation tables from cached results ($0)")
    cli.add_argument("--resamples", type=int, default=10_000)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--refresh", action="store_true", help="score again, ignoring the cache")
    cli.add_argument("--out", type=Path, help="also write the tables to this file")
    args = cli.parse_args(argv)
    text = build(args.resamples, args.seed, args.refresh)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
