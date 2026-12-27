"""The chosen stack on all 511,962 documents (EVALS E37), next to the 50K subset's numbers.

    uv run python -m enterprise_qa.full_corpus embed     # Voyage: paid past the free tokens
    uv run python -m enterprise_qa.full_corpus index-keyword   # BM25 with the metadata header
    uv run python -m enterprise_qa.full_corpus index-vectors   # HNSW fp16, after embed
    uv run python -m enterprise_qa.retrieve run --split dev --corpus full   # then --split test
    uv run python -m enterprise_qa.full_corpus report --split dev
    uv run python -m enterprise_qa.full_corpus losses --split test --judged SUBSET FULL
    uv run python -m enterprise_qa.full_corpus wrong --split dev ANSWERS JUDGED   # E43, $0

`embed` reuses the subset's vectors for every chunk whose id and text match (209,155) and
embeds the rest with voyage-4-lite, saving every 10,000 chunks so an interrupted run resumes
where it stopped. Vectors are kept as float16 in one memory-mapped file (2.1M x 1024 is 4.4 GB),
since the index stores them at fp16 anyway. The subset's own indices are not touched.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from enterprise_qa.chunking import Chunk, load_chunks
from enterprise_qa.config import ROOT, load_config
from enterprise_qa.embed_eval import MODELS, embedder
from enterprise_qa.meta_eval import BASE

FULL = f"{BASE}-full"
SAVE_EVERY = 10_000


def vector_dir() -> Path:
    return load_config().paths.cache / "vectors"


def vectors_path(model: str) -> Path:
    return vector_dir() / f"{FULL}--{model}.f16.npy"


def reuse_rows(chunks: list[Chunk], model: str) -> tuple[np.ndarray, np.ndarray]:
    """Row of each chunk in the subset's vectors, or -1 when it must be embedded."""
    base = load_chunks(BASE)
    known = {c.chunk_id: (c.text, row) for row, c in enumerate(base)}
    rows = np.full(len(chunks), -1, dtype=np.int64)
    for i, c in enumerate(chunks):
        text, row = known.get(c.chunk_id, ("", -1))
        if row >= 0 and text == c.text:
            rows[i] = row
    return rows, np.flatnonzero(rows < 0)


def embed() -> Path:
    from dotenv import load_dotenv

    model = MODELS[load_config().embedding.model]
    out = vectors_path(model.name)
    if out.exists():
        print(f"{out} exists")
        return out
    chunks = load_chunks(FULL)
    rows, missing = reuse_rows(chunks, model.name)
    tokens = sum(chunks[i].tokens for i in missing)
    print(f"{FULL}: {len(chunks):,} chunks; reusing {len(chunks) - len(missing):,}, "
          f"embedding {len(missing):,} (~{tokens / 1e6:.1f}M tokens)", flush=True)  # fmt: skip
    load_dotenv(ROOT / ".env")
    encoder = embedder(model)
    parts = vector_dir() / f"{FULL}--{model.name}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    start, done = time.perf_counter(), 0
    for first in range(0, len(missing), SAVE_EVERY):
        part = parts / f"{first:08d}.npy"
        if part.exists():
            continue
        batch = [chunks[i] for i in missing[first : first + SAVE_EVERY]]
        vectors = encoder.encode([c.titled for c in batch], [c.tokens + 20 for c in batch])
        if not np.isfinite(vectors).all() or len(vectors) != len(batch):
            raise SystemExit(f"bad vectors in the part starting at {first}")
        np.save(part, vectors.astype(np.float16))
        done += sum(c.tokens for c in batch)
        seconds = time.perf_counter() - start
        used = encoder.used() / 1e6
        print(f"{min(first + SAVE_EVERY, len(missing)):,} of {len(missing):,} chunks, "
              f"{seconds / 60:.0f} min, {done / seconds * 60 / 1e6:.1f}M tokens/min, "
              f"{used:.1f}M {model.name} tokens used in all", flush=True)  # fmt: skip

    base = np.load(vector_dir() / f"{BASE}--{model.name}.npy", mmap_mode="r")
    tmp = out.with_name(f"{out.stem}.tmp.npy")
    matrix = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float16, shape=(len(chunks), base.shape[1])
    )
    have = np.flatnonzero(rows >= 0)
    matrix[have] = base[rows[have]].astype(np.float16)
    for first in range(0, len(missing), SAVE_EVERY):
        matrix[missing[first : first + SAVE_EVERY]] = np.load(parts / f"{first:08d}.npy")
    matrix.flush()
    del matrix
    tmp.replace(out)
    for part in parts.glob("*.npy"):
        part.unlink()
    parts.rmdir()
    print(f"wrote {out}")
    return out


def keyword_index_name() -> str:
    return f"chunks-{FULL}-meta"


def vector_index_name() -> str:
    from enterprise_qa.stack_eval import PRECISION

    return f"vectors-{FULL}-{PRECISION}"


def full_headers() -> dict[str, str]:
    """The metadata header of every document (meta_eval.header), built once and cached."""
    import json

    from enterprise_qa.meta_eval import cache, header
    from enterprise_qa.parsing.run import iter_parsed

    path = cache() / "headers-full.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {doc.doc_id: header(doc) for doc in iter_parsed()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out) + "\n")
    return out


def index_keyword() -> None:
    """BM25 over header + title + text, as the subset's `chunks-blocks-400-extras-meta`."""
    from opensearchpy.helpers import streaming_bulk
    from tqdm import tqdm

    from enterprise_qa.bm25 import INDEX_BODY, connect
    from enterprise_qa.meta_eval import with_header

    chunks, heads = load_chunks(FULL), full_headers()
    client, index = connect(), keyword_index_name()
    if client.indices.exists(index=index) and client.count(index=index)["count"] == len(chunks):
        print(f"{index} holds all {len(chunks):,} chunks")
        return
    client.indices.delete(index=index, ignore_unavailable=True)
    body = {**INDEX_BODY, "settings": {"index": {**INDEX_BODY["settings"]["index"],
                                                 "refresh_interval": "-1"}}}  # fmt: skip
    client.indices.create(index=index, body=body)
    actions = (
        {"_index": index, "_id": c.chunk_id, "_source": {"text": with_header(c, heads)}}
        for c in chunks
    )
    for _ in tqdm(streaming_bulk(client, actions, chunk_size=2_000, request_timeout=600),
                  total=len(chunks), unit="chunk", mininterval=30):  # fmt: skip
        pass  # raises on any failure
    client.indices.put_settings(index=index, body={"index": {"refresh_interval": "1s"}})
    client.indices.refresh(index=index, request_timeout=3600)
    client.indices.forcemerge(index=index, max_num_segments=1, request_timeout=7200)
    if (count := client.count(index=index)["count"]) != len(chunks):
        raise SystemExit(f"{index} holds {count:,} chunks, expected {len(chunks):,}")
    print(f"{index}: {count:,} chunks")


def index_vectors(with_acl: bool = False) -> None:
    """HNSW fp16 with the subset's settings (D22), from the memory-mapped vectors. With
    `with_acl`, each chunk carries its document's ACL (`acl build --corpus full`), so filtered
    k-NN uses `terms acl` (D33). It replaces the index of the same name; the vectors are the
    same, the graph is built anew (`knn-compare` measures the difference)."""
    from enterprise_qa import acl as acl_module
    from enterprise_qa.stack_eval import PRECISION
    from enterprise_qa.store_eval import chunk_sources, load_opensearch

    model = load_config().embedding.model
    chunks = load_chunks(FULL)
    vectors = np.load(vectors_path(model), mmap_mode="r")
    if len(vectors) != len(chunks):
        raise SystemExit(f"{len(vectors):,} vectors for {len(chunks):,} chunks")
    acl = acl_module.load("full") if with_acl else None
    if acl is not None and (missing := sum(c.doc_id not in acl.docs for c in chunks)):
        raise SystemExit(f"{missing:,} chunks have no ACL: rerun `acl build --corpus full`")
    load_opensearch(chunks, chunk_sources(chunks), vectors, FULL, (PRECISION,), acl=acl)


REPORT_METRICS = ("recall@10", "mrr", "facts in 5000")


def phase0_baseline(split: str, full_runs: dict) -> dict:
    """Phase 0's BM25 over whole documents (E1, full corpus) against the chosen stack on the
    full corpus: the same corpus, so the gain is the search alone. Documents in first-seen order."""
    import json

    from enterprise_qa.retrieval_metrics import bootstrap_means
    from enterprise_qa.retrieval_metrics import score as score_docs
    from enterprise_qa.stack_eval import split_questions

    path = load_config().paths.cache / "retrieval" / "bm25-full.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    bm25 = {r["question_id"]: r["doc_ids"] for r in rows}
    questions = [q for q in split_questions(split) if q.gold_doc_ids]
    stack = {q: list(dict.fromkeys(c.split("#")[0] for c in r.chunk_ids))
             for q, r in full_runs.items()}  # fmt: skip
    metrics = ("recall@10", "mrr")
    scored = {name: {q.question_id: score_docs(run[q.question_id], q.gold_doc_ids, (5, 10))
                     for q in questions}
              for name, run in (("bm25", bm25), ("stack", stack))}  # fmt: skip
    gaps = [
        {m: scored["stack"][q][m] - scored["bm25"][q][m] for m in metrics} for q in scored["bm25"]
    ]
    delta = bootstrap_means(gaps, 2_000, 0)
    means = {
        n: {m: float(np.mean([s[q][m] for q in s])) for m in metrics} for n, s in scored.items()
    }
    print("\nFull corpus, Phase 0 BM25 (E1) → chosen stack, document level:")
    for m in metrics:
        d = delta[m]
        print(f"- {m}: {means['bm25'][m]:.3f} → {means['stack'][m]:.3f} "
              f"({d.mean:+.3f}, {d.low:+.3f} to {d.high:+.3f})")  # fmt: skip
    return {"means": means, "delta": {m: delta[m].model_dump() for m in metrics}}


STAGES = ("top 10", "reranked, below 10", "fused 101-300", "not in top 300")


def gold_stages(chunk_ids: list[str], gold_doc_ids: tuple[str, ...]) -> list[str]:
    """Where each gold document ends up in a `retrieve run` ranking: the reranked top 100
    chunks come first, then the rest of the fused top 300."""
    docs = list(dict.fromkeys(c.split("#")[0] for c in chunk_ids))
    pool = {c.split("#")[0] for c in chunk_ids[:100]}
    return [STAGES[0] if g in docs[:10] else STAGES[1] if g in pool
            else STAGES[2] if g in docs else STAGES[3] for g in gold_doc_ids]  # fmt: skip


def losses(split: str, judged: tuple[Path, Path] | None = None) -> None:
    """Where the full corpus loses gold documents (stage of each gold document, subset and
    full), and, given both judgement files (subset, full), which answers flip and why."""
    import json
    from collections import Counter

    from enterprise_qa.retrieve import load
    from enterprise_qa.stack_eval import split_questions

    questions = [q for q in split_questions(split) if q.gold_doc_ids]
    runs = {"subset": load(split), "full": load(split, "full")}
    print(f"\n### {split}: gold documents by stage ({len(questions)} questions)\n")
    print("| Corpus | " + " | ".join(STAGES) + " |\n| --- |" + " ---: |" * len(STAGES))
    for corpus, run in runs.items():
        stages = (gold_stages(run[q.question_id].chunk_ids, q.gold_doc_ids) for q in questions)
        counts = Counter(s for row in stages for s in row)
        n = sum(counts.values())
        print(f"| {corpus} | " + " | ".join(f"{counts[s]} ({counts[s] / n:.1%})" for s in STAGES)
              + " |")  # fmt: skip
    if judged is None:
        return
    sub, full = ({r["question_id"]: r for r in map(json.loads, p.read_text().splitlines())}
                 for p in judged)  # fmt: skip
    lost = [q for q in sub if sub[q]["correct"] and not full[q]["correct"]]
    gained = sum(not sub[q]["correct"] and full[q]["correct"] for q in sub)
    print(f"\nRight on the subset, wrong on the full corpus: {len(lost)}; the reverse: {gained}")
    for label, ok in (("gold document in the context", True), ("gold document missing", False)):
        ids = [q for q in lost if full[q]["gold_in_context"] is ok]
        outcomes = Counter(full[q]["outcome"] for q in ids).most_common()
        print(f"- {label}: {len(ids)} (" + ", ".join(f"{k} {v}" for k, v in outcomes) + ")")


WRONG_CAUSES = ("abstained", "gold docs missing, several needed", "gold doc missing",
                "gold doc in, facts < 0.9", "facts in context")  # fmt: skip


def wrong_cause(abstained: bool, all_gold_in: bool, n_gold: int, facts: float) -> str:
    """Why one wrong answer is wrong, as far as the context shows (E43): it declined, a gold
    document never reached it, its chunks held under 90% of the answer's words, or they held
    the answer and the model still got it wrong."""
    if abstained:
        return WRONG_CAUSES[0]
    if not all_gold_in:
        return WRONG_CAUSES[1] if n_gold > 1 else WRONG_CAUSES[2]
    return WRONG_CAUSES[3] if facts < 0.9 else WRONG_CAUSES[4]


def wrong_answers(split: str, answers: Path, judged: Path) -> dict[str, list[str]]:
    """Wrong answers of one run with gold documents, by cause and question type (E43)."""
    import json
    from collections import Counter

    from enterprise_qa.chunk_eval import facts_found
    from enterprise_qa.stack_eval import split_questions

    marks = {r["question_id"]: r for r in map(json.loads, judged.read_text().splitlines())}
    rows = {r["question_id"]: r for r in map(json.loads, answers.read_text().splitlines())}
    questions = [q for q in split_questions(split) if q.question_id in marks]
    wanted = {d for q in questions for d in q.gold_doc_ids}
    gold = {c.doc_id: c.text for c in load_chunks("whole") if c.doc_id in wanted}
    causes: dict[str, list[str]] = {c: [] for c in WRONG_CAUSES}
    types: dict[str, Counter] = {}
    for q in questions:
        types.setdefault(q.question_type, Counter())["n"] += 1
        if marks[q.question_id]["correct"]:
            continue
        context = rows[q.question_id]["context"]
        seen = {c["doc_id"] for c in context}
        text = "\n".join(c["text"] for c in context if c["doc_id"] in q.gold_doc_ids)
        facts = facts_found(q.answer_facts, "\n".join(gold[d] for d in q.gold_doc_ids), text)
        all_in = all(d in seen for d in q.gold_doc_ids)
        abstained = bool(rows[q.question_id]["abstained"])
        cause = wrong_cause(abstained, all_in, len(q.gold_doc_ids), facts)
        causes[cause].append(q.question_id)
        types[q.question_type][cause] += 1
    wrong = sum(len(v) for v in causes.values())
    print(f"\n### {split}: {wrong} wrong of {len(questions)} answers with gold documents\n")
    print("| Cause | Answers | Points |\n| --- | ---: | ---: |")
    for cause, ids in causes.items():
        print(f"| {cause} | {len(ids)} | {100 * len(ids) / len(questions):.1f} |")
    print("\n| Type | n | " + " | ".join(WRONG_CAUSES) + " |\n| --- |" + " ---: |" * 6)
    for t, c in types.items():
        print(f"| {t} | {c['n']} | " + " | ".join(str(c[x]) for x in WRONG_CAUSES) + " |")
    return causes


def retrieval_report(split: str) -> dict:
    """The served stack (`retrieve run`) on the subset and on the full corpus, same questions."""
    import json

    from enterprise_qa.rerank_eval import Scorer
    from enterprise_qa.retrieval_metrics import bootstrap_means, percentile
    from enterprise_qa.retrieve import load
    from enterprise_qa.stack_eval import split_questions

    subset_runs, full_runs = load(split), load(split, "full")
    if not full_runs:
        raise SystemExit(f"no full-corpus run for {split}: `retrieve run --corpus full`")
    scores = {}
    for corpus, chunks, runs in (("subset", BASE, subset_runs), ("full", FULL, full_runs)):
        scorer = Scorer(chunks, "whole-extras", split)
        scores[corpus] = scorer.score({q.question_id: runs[q.question_id].chunk_ids
                                       for q in scorer.questions})  # fmt: skip
    ids = list(scores["full"])
    gaps = [{m: scores["full"][q][m] - scores["subset"][q][m] for m in REPORT_METRICS} for q in ids]
    delta = bootstrap_means(gaps, 2_000, 0)
    means = {c: {m: sum(s[q][m] for q in ids) / len(ids) for m in REPORT_METRICS}
             for c, s in scores.items()}  # fmt: skip
    latency = {
        c: {step: {p: percentile([r.latency_ms[step] for r in runs.values()], p)
                   for p in (50, 95, 99)} for step in ("bm25", "knn", "rerank", "total")}
        for c, runs in (("subset", subset_runs), ("full", full_runs))
    }  # fmt: skip
    print(f"\n### {split}: {len(ids)} questions with gold documents\n")
    print("| Corpus | Recall@10 | MRR | Facts in 5,000 |\n| --- | ---: | ---: | ---: |")
    for c in ("subset", "full"):
        print(f"| {c} | " + " | ".join(f"{means[c][m]:.3f}" for m in REPORT_METRICS) + " |")
    print("| full − subset, 95% paired | " + " | ".join(
        f"{delta[m].mean:+.3f} ({delta[m].low:+.3f} to {delta[m].high:+.3f})"
        for m in REPORT_METRICS) + " |")  # fmt: skip
    print("\n| Step, P50 / P95 / P99 ms | subset | full |\n| --- | --- | --- |")
    for step in ("bm25", "knn", "rerank", "total"):
        cells = [" / ".join(f"{latency[c][step][p]:,.0f}" for p in (50, 95, 99))
                 for c in ("subset", "full")]  # fmt: skip
        print(f"| {step} | {cells[0]} | {cells[1]} |")
    by_type: dict[str, dict[str, list[float]]] = {}
    for q in split_questions(split):
        if q.question_id in scores["full"]:
            t = by_type.setdefault(q.question_type, {"subset": [], "full": []})
            for c in ("subset", "full"):
                t[c].append(scores[c][q.question_id]["recall@10"])
    print("\nRecall@10 by question type (subset → full, n):")
    for t, v in sorted(by_type.items()):
        print(f"- {t}: {np.mean(v['subset']):.3f} → {np.mean(v['full']):.3f} ({len(v['full'])})")
    baseline = phase0_baseline(split, full_runs)
    result = {"split": split, "n": len(ids), "means": means, "phase0_bm25": baseline,
              "delta": {m: delta[m].model_dump() for m in REPORT_METRICS}, "latency_ms": latency,
              "by_type": {t: {c: float(np.mean(x)) for c, x in v.items()}
                          for t, v in by_type.items()}}  # fmt: skip
    out = load_config().paths.cache / "metrics" / f"full-corpus-{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def knn_path(name: str) -> Path:
    return load_config().paths.cache / "acl" / f"full-knn-dev-{name}.jsonl"


def knn_snapshot(name: str) -> Path:
    """Unfiltered k-NN top 300 per dev question on the full vector index, from cached query
    vectors ($0): taken before the index is rebuilt with `acl`, and again after, to compare."""
    import json

    from enterprise_qa.bm25 import connect
    from enterprise_qa.chunk_eval import DEPTH
    from enterprise_qa.stack_eval import EF_SEARCH, question_vectors, split_questions

    client, index = connect(), vector_index_name()
    client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{index}")
    questions = split_questions("dev")
    vectors = question_vectors("dev", questions)
    out = knn_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for q, v in zip(questions, vectors, strict=True):
            knn = {"vector": v.tolist(), "k": DEPTH, "method_parameters": {"ef_search": EF_SEARCH}}
            body = {"size": DEPTH, "_source": False, "query": {"knn": {"embedding": knn}}}
            hits = client.search(index=index, body=body, request_timeout=120)["hits"]["hits"]
            f.write(json.dumps({"question_id": q.question_id, "ids": [h["_id"] for h in hits]}))
            f.write("\n")
    print(f"wrote {out} ({len(questions)} questions)")
    return out


def knn_exact() -> Path:
    """Exact top 300 per dev question over all 2.1M chunk vectors (numpy, $0): the ground
    truth that says which of two k-NN snapshots finds more of the true neighbours."""
    import json

    from enterprise_qa.acl_eval import blockwise_scores, top_k
    from enterprise_qa.chunk_eval import DEPTH
    from enterprise_qa.stack_eval import question_vectors, split_questions

    ids = [c.chunk_id for c in load_chunks(FULL)]
    matrix = np.load(vectors_path(load_config().embedding.model), mmap_mode="r")
    questions = split_questions("dev")
    vectors = question_vectors("dev", questions)
    out = knn_path("exact")
    with out.open("w") as f:
        for q, v in zip(questions, vectors, strict=True):
            best = top_k(blockwise_scores(matrix, v), ids, None, DEPTH)
            f.write(json.dumps({"question_id": q.question_id, "ids": best}) + "\n")
    print(f"wrote {out}")
    return out


def knn_compare(before: str, after: str) -> dict:
    """Overlap of two snapshots' top 10 and top 300, per question."""
    import json

    def read(name: str) -> dict[str, list[str]]:
        rows = map(json.loads, knn_path(name).read_text().splitlines())
        return {r["question_id"]: r["ids"] for r in rows}

    a, b = read(before), read(after)
    out = {}
    for k in (10, 300):
        shares = sorted(len(set(a[q][:k]) & set(b[q][:k])) / k for q in a)
        out[f"top{k}"] = {"mean": float(np.mean(shares)), "min": shares[0],
                          "identical": sum(s == 1.0 for s in shares)}  # fmt: skip
    out["same_order_top10"] = sum(a[q][:10] == b[q][:10] for q in a)
    out["questions"] = len(a)
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    cli = argparse.ArgumentParser(description="the chosen stack on the full corpus")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("embed", help="vectors for every chunk of the full corpus")
    commands.add_parser("index-keyword", help="BM25 index with the metadata header")
    vectors_cli = commands.add_parser("index-vectors", help="HNSW fp16 index, after `embed`")
    vectors_cli.add_argument("--acl", action="store_true", help="add each chunk's ACL (D33)")
    report = commands.add_parser("report", help="subset against full corpus, retrieval")
    report.add_argument("--split", default="dev", choices=("dev", "test"))
    lost = commands.add_parser("losses", help="where the full corpus loses gold documents")
    lost.add_argument("--split", default="dev", choices=("dev", "test"))
    lost.add_argument("--judged", nargs=2, type=Path, metavar=("SUBSET", "FULL"),
                      help="judgement files of the same split, subset then full")  # fmt: skip
    wrong = commands.add_parser("wrong", help="wrong answers of one run, by cause (E43)")
    wrong.add_argument("--split", default="dev", choices=("dev", "test"))
    wrong.add_argument("answers", type=Path)
    wrong.add_argument("judged", type=Path)
    snap = commands.add_parser("knn-snapshot", help="unfiltered k-NN top 300 on dev ($0)")
    snap.add_argument("name")
    commands.add_parser("knn-exact", help="exact top 300 on dev, the ground truth ($0)")
    compare = commands.add_parser("knn-compare", help="overlap of two k-NN snapshots")
    compare.add_argument("before")
    compare.add_argument("after")
    args = cli.parse_args()
    if args.command == "knn-exact":
        knn_exact()
    elif args.command == "knn-snapshot":
        knn_snapshot(args.name)
    elif args.command == "knn-compare":
        knn_compare(args.before, args.after)
    elif args.command == "embed":
        embed()
    elif args.command == "index-keyword":
        index_keyword()
    elif args.command == "index-vectors":
        index_vectors(args.acl)
    elif args.command == "report":
        retrieval_report(args.split)
    elif args.command == "losses":
        losses(args.split, tuple(args.judged) if args.judged else None)
    elif args.command == "wrong":
        wrong_answers(args.split, args.answers, args.judged)


if __name__ == "__main__":
    main()
