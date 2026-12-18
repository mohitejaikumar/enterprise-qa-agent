"""Build and load the frozen evaluation sets: dev/test split, corpus subset, hidden evidence.

Run `python -m enterprise_qa.eval_sets` to write them. Existing files are never changed.
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import duckdb
from pydantic import BaseModel, ConfigDict, TypeAdapter

from enterprise_qa.config import Split, load_config
from enterprise_qa.data import load_questions
from enterprise_qa.schemas import Question, QuestionType, Source

SPLIT_FILE = "split.json"
SUBSET_FILE = "subset_doc_ids.txt"
HIDDEN_EVIDENCE_FILE = "hidden_evidence.json"

HIDDEN_EVIDENCE_TYPES: tuple[QuestionType, ...] = (
    "basic", "semantic", "intra_document_reasoning", "miscellaneous",
)  # fmt: skip


class FrozenFileChanged(RuntimeError):
    pass


class HiddenEvidence(BaseModel):
    """A dev question and the gold documents to hide from search when asking it."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    hidden_doc_ids: tuple[str, ...]


_HIDDEN_EVIDENCE_LIST = TypeAdapter(list[HiddenEvidence])


def load_split() -> dict[str, list[str]]:
    return json.loads((load_config().paths.eval_sets / SPLIT_FILE).read_text())


def load_subset() -> set[str]:
    return set((load_config().paths.eval_sets / SUBSET_FILE).read_text().split())


def load_hidden_evidence() -> list[HiddenEvidence]:
    path = load_config().paths.eval_sets / HIDDEN_EVIDENCE_FILE
    return _HIDDEN_EVIDENCE_LIST.validate_json(path.read_text())


def load_doc_sources() -> dict[str, Source]:
    """Source of every document, without reading document text."""
    # Three ids are shared by documents from two sources; min() picks one whatever the row order.
    rows = duckdb.execute(
        "select doc_id, min(source_type) from read_parquet(?) group by doc_id",
        [str(load_config().paths.documents)],
    ).fetchall()
    return dict(rows)


def _pick(ids: Iterable[str], n: int, *, seed: int, purpose: str) -> list[str]:
    """Pseudo-random sample of n ids that depends only on the seed, purpose and ids."""

    def rank(id_: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{purpose}:{id_}".encode()).hexdigest(), id_

    ranked = sorted(ids, key=rank)
    if n > len(ranked):
        raise ValueError(f"{purpose}: need {n} ids, only {len(ranked)} available")
    return ranked[:n]


def allocate[K: str](total: int, weights: Mapping[K, int]) -> dict[K, int]:
    """Share out total in proportion to weights by largest remainder; ties go to larger weights."""
    weight_sum = sum(weights.values())
    shares = {k: total * w // weight_sum for k, w in weights.items()}
    by_remainder = sorted(
        weights, key=lambda k: (-(total * weights[k] % weight_sum), -weights[k], k)
    )
    for k in by_remainder[: total - sum(shares.values())]:
        shares[k] += 1
    return shares


def linked_groups(questions: Iterable[Question]) -> list[set[str]]:
    """Groups of two or more question ids connected by shared gold documents."""
    groups: list[tuple[set[str], set[str]]] = []  # (question ids, gold doc ids)
    for q in questions:
        ids, docs = {q.question_id}, set(q.gold_doc_ids)
        apart = []
        for group in groups:
            if docs & group[1]:
                ids |= group[0]
                docs |= group[1]
            else:
                apart.append(group)
        groups = [*apart, (ids, docs)]
    return sorted((ids for ids, _ in groups if len(ids) > 1), key=min)


def _keep_groups_together(dev: set[str], questions: list[Question], config: Split) -> set[str]:
    """Swap same-type questions between dev and test until no gold document is in both."""
    type_of = {q.question_id: q.question_type for q in questions}
    groups = linked_groups(questions)
    linked = set().union(*groups)
    for group in groups:
        to_dev = 2 * len(group & dev) >= len(group)
        for id_ in sorted(group - dev if to_dev else group & dev):
            swappable = {
                other
                for other, t in type_of.items()
                if t == type_of[id_] and other not in linked and (other in dev) == to_dev
            }
            [other] = _pick(swappable, 1, seed=config.seed, purpose=f"swap:{id_}")
            dev = dev ^ {id_, other}
    return dev


def build_split(questions: Iterable[Question], config: Split) -> dict[str, list[str]]:
    """Stratified dev/test split in which no gold document serves both sides."""
    questions = list(questions)
    by_type: dict[QuestionType, list[str]] = defaultdict(list)
    for q in questions:
        by_type[q.question_type].append(q.question_id)

    total = sum(map(len, by_type.values()))
    if total != config.dev + config.test:
        raise ValueError(f"{total} questions do not fill {config.dev} dev + {config.test} test")

    dev: set[str] = set()
    for question_type, ids in by_type.items():
        n_dev, remainder = divmod(len(ids) * config.dev, total)
        if remainder:
            raise ValueError(f"{len(ids)} {question_type} questions do not divide evenly")
        dev.update(_pick(ids, n_dev, seed=config.seed, purpose="split"))
    dev = _keep_groups_together(dev, questions, config)
    test = {id_ for ids in by_type.values() for id_ in ids} - dev
    return {"dev": sorted(dev), "test": sorted(test)}


def build_subset(
    questions: Iterable[Question], doc_sources: Mapping[str, Source], config: Split
) -> list[str]:
    """Every gold document, plus distractors in proportion to each source's corpus share."""
    gold = {doc_id for q in questions for doc_id in q.gold_doc_ids}
    if missing := gold - doc_sources.keys():
        raise ValueError(f"gold documents not in the corpus: {sorted(missing)}")

    candidates: dict[Source, list[str]] = defaultdict(list)
    for doc_id, source in doc_sources.items():
        if doc_id not in gold:
            candidates[source].append(doc_id)

    subset = set(gold)
    quotas = allocate(config.subset_docs - len(gold), Counter(doc_sources.values()))
    for source, n in quotas.items():
        subset.update(_pick(candidates[source], n, seed=config.seed, purpose="subset"))
    return sorted(subset)


def build_hidden_evidence(
    questions: Iterable[Question], dev_ids: Iterable[str], config: Split
) -> list[HiddenEvidence]:
    dev = set(dev_ids)
    eligible = {
        q.question_id: q
        for q in questions
        if q.question_id in dev
        and q.question_type in HIDDEN_EVIDENCE_TYPES
        and len(q.gold_doc_ids) == 1
    }
    quotas = allocate(config.hidden_evidence, Counter(q.question_type for q in eligible.values()))
    picked: list[str] = []
    for question_type, n in quotas.items():
        ids = [id_ for id_, q in eligible.items() if q.question_type == question_type]
        picked += _pick(ids, n, seed=config.seed, purpose="hidden_evidence")
    return [
        HiddenEvidence(question_id=id_, hidden_doc_ids=eligible[id_].gold_doc_ids)
        for id_ in sorted(picked)
    ]


def build_files(
    questions: list[Question], doc_sources: Mapping[str, Source], config: Split
) -> dict[str, str]:
    """Text of every eval-set file, keyed by file name."""
    split = build_split(questions, config)
    hidden = build_hidden_evidence(questions, split["dev"], config)
    return {
        SPLIT_FILE: json.dumps(split, indent=2) + "\n",
        SUBSET_FILE: "\n".join(build_subset(questions, doc_sources, config)) + "\n",
        HIDDEN_EVIDENCE_FILE: _HIDDEN_EVIDENCE_LIST.dump_json(hidden, indent=2).decode() + "\n",
    }


def write_frozen(directory: Path, files: Mapping[str, str]) -> list[Path]:
    """Write the missing files and return them. Writes nothing if any existing file would change."""
    missing = {directory / name: text for name, text in files.items()}
    for path in list(missing):
        if path.exists():
            if path.read_text() != missing.pop(path):
                raise FrozenFileChanged(f"{path} is frozen and would change; nothing was written")
    directory.mkdir(parents=True, exist_ok=True)
    for path, text in missing.items():
        path.write_text(text)
    return list(missing)


def main() -> None:
    config = load_config()
    files = build_files(load_questions(), load_doc_sources(), config.split)
    try:
        written = write_frozen(config.paths.eval_sets, files)
    except FrozenFileChanged as e:
        raise SystemExit(f"error: {e}") from e
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
