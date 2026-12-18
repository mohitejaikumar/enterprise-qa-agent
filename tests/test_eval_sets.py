import random
from collections import Counter

import pytest

from enterprise_qa import eval_sets
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import FrozenFileChanged, allocate, write_frozen

CONFIG = load_config().split

needs_questions = pytest.mark.skipif(
    not load_config().paths.questions.exists(), reason="questions file not downloaded"
)
needs_documents = pytest.mark.skipif(
    not load_config().paths.documents.exists(), reason="documents file (1.4 GB) not downloaded"
)


@pytest.fixture(scope="module")
def questions():
    return {q.question_id: q for q in load_questions()}


@pytest.fixture(scope="module")
def doc_sources():
    return eval_sets.load_doc_sources()


@pytest.fixture(scope="module")
def files(questions, doc_sources):
    return eval_sets.build_files(list(questions.values()), doc_sources, CONFIG)


def test_split_is_disjoint_and_sorted():
    split = eval_sets.load_split()
    assert split.keys() == {"dev", "test"}
    assert (len(split["dev"]), len(split["test"])) == (300, 200)
    assert len({*split["dev"], *split["test"]}) == 500
    assert all(ids == sorted(ids) for ids in split.values())


@needs_questions
def test_split_has_exact_counts_per_type(questions):
    split = eval_sets.load_split()
    assert {*split["dev"], *split["test"]} == questions.keys()
    counts = {
        name: Counter(questions[id_].question_type for id_ in ids) for name, ids in split.items()
    }
    assert counts["dev"] == {
        "basic": 105, "semantic": 75, "intra_document_reasoning": 24, "project_related": 24,
        "constrained": 18, "conflicting_info": 12, "completeness": 12, "miscellaneous": 12,
        "info_not_found": 12, "high_level": 6,
    }  # fmt: skip
    assert counts["test"] == {
        "basic": 70, "semantic": 50, "intra_document_reasoning": 16, "project_related": 16,
        "constrained": 12, "conflicting_info": 8, "completeness": 8, "miscellaneous": 8,
        "info_not_found": 8, "high_level": 4,
    }  # fmt: skip


@needs_questions
def test_no_gold_document_serves_both_dev_and_test(questions):
    gold = {
        name: {doc_id for id_ in ids for doc_id in questions[id_].gold_doc_ids}
        for name, ids in eval_sets.load_split().items()
    }
    assert not gold["dev"] & gold["test"]


@needs_questions
@needs_documents
def test_frozen_files_match_a_rebuild(files):
    directory = load_config().paths.eval_sets
    assert {name: (directory / name).read_text() for name in files} == files


@needs_questions
@needs_documents
def test_build_ignores_row_order_but_not_seed(questions, doc_sources, files):
    rng = random.Random(0)
    shuffled_questions = list(questions.values())
    shuffled_docs = list(doc_sources.items())
    rng.shuffle(shuffled_questions)
    rng.shuffle(shuffled_docs)
    assert eval_sets.build_files(shuffled_questions, dict(shuffled_docs), CONFIG) == files

    reseeded = CONFIG.model_copy(update={"seed": CONFIG.seed + 1})
    rebuilt = eval_sets.build_files(list(questions.values()), doc_sources, reseeded)
    assert all(rebuilt[name] != files[name] for name in files)


@needs_questions
@needs_documents
def test_subset_holds_all_gold_and_proportional_distractors(questions, doc_sources):
    lines = (load_config().paths.eval_sets / eval_sets.SUBSET_FILE).read_text().splitlines()
    assert lines == sorted(lines)
    subset = eval_sets.load_subset()
    assert len(lines) == len(subset) == CONFIG.subset_docs
    assert subset <= doc_sources.keys()

    gold = {doc_id for q in questions.values() for doc_id in q.gold_doc_ids}
    assert gold <= subset

    distractors = Counter(doc_sources[doc_id] for doc_id in subset - gold)
    for source, count in Counter(doc_sources.values()).items():
        expected = count / len(doc_sources) * len(subset - gold)
        assert abs(distractors[source] - expected) < 1


@needs_questions
def test_hidden_evidence_is_single_gold_dev_questions(questions):
    hidden = eval_sets.load_hidden_evidence()
    ids = [h.question_id for h in hidden]
    assert len(set(ids)) == len(ids) == CONFIG.hidden_evidence
    assert set(ids) <= set(eval_sets.load_split()["dev"])
    for h in hidden:
        assert len(h.hidden_doc_ids) == 1
        assert h.hidden_doc_ids == questions[h.question_id].gold_doc_ids
    assert Counter(questions[id_].question_type for id_ in ids) == {
        "basic": 20, "semantic": 14, "intra_document_reasoning": 4, "miscellaneous": 2,
    }  # fmt: skip


def test_allocate_sums_to_total_and_breaks_ties_by_weight():
    assert allocate(10, {"a": 1, "b": 1, "c": 1}) == {"a": 4, "b": 3, "c": 3}
    assert allocate(40, {"a": 24, "b": 105, "c": 75, "d": 12}) == {"a": 4, "b": 20, "c": 14, "d": 2}


def test_frozen_files_are_never_overwritten(tmp_path):
    directory = tmp_path / "sets"
    original = {"a.txt": "1\n", "b.txt": "2\n"}
    assert len(write_frozen(directory, original)) == 2
    assert write_frozen(directory, original) == []

    with pytest.raises(FrozenFileChanged, match="b.txt"):
        write_frozen(directory, {"new.txt": "3\n", "a.txt": "1\n", "b.txt": "changed\n"})
    assert {p.name: p.read_text() for p in directory.iterdir()} == original


@needs_questions
@needs_documents
def test_cli_is_quiet_when_identical_and_refuses_changes(tmp_path, monkeypatch, capsys, files):
    config = load_config()
    paths = config.paths.model_copy(update={"eval_sets": tmp_path})
    monkeypatch.setattr(
        eval_sets, "load_config", lambda: config.model_copy(update={"paths": paths})
    )
    write_frozen(tmp_path, files)
    eval_sets.main()
    assert capsys.readouterr().out == ""

    changed = tmp_path / eval_sets.SPLIT_FILE
    changed.write_text("{}")
    with pytest.raises(SystemExit, match="frozen"):
        eval_sets.main()
    assert changed.read_text() == "{}"
