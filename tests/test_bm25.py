import uuid
from pathlib import Path

import pytest
from opensearchpy import OpenSearch

from enterprise_qa import bm25
from enterprise_qa.config import load_config
from enterprise_qa.schemas import Document, Question


def make_doc(doc_id: str, title: str, content: str) -> Document:
    return Document(doc_id=doc_id, source="slack", title=title, content=content)


DOCS = [
    make_doc("d1", "GPU quota", "The burst quota is 40 nodes."),
    make_doc("d2", "Lunch menu", "Tacos on Friday."),
    make_doc("d3", "Quota review", "Finance reviews the quota each quarter."),
]


def test_index_matches_the_papers_settings():
    assert bm25.INDEX_BODY["settings"]["index"] == {"number_of_shards": 1, "number_of_replicas": 0}
    assert bm25.INDEX_BODY["mappings"]["properties"]["text"] == {
        "type": "text",
        "analyzer": "standard",
    }


def test_bulk_action_joins_title_and_content():
    assert bm25.bulk_action("idx", DOCS[0]) == {
        "_index": "idx",
        "_id": "d1",
        "_source": {"text": "GPU quota\n\nThe burst quota is 40 nodes."},
    }


def test_search_body_is_a_plain_match_query():
    assert bm25.search_body("what is the quota?", 10) == {
        "query": {"match": {"text": {"query": "what is the quota?"}}},
        "size": 10,
        "_source": False,
    }


def test_parse_doc_ids_keeps_rank_order():
    response = {"hits": {"hits": [{"_id": "b", "_score": 2.0}, {"_id": "a", "_score": 1.0}]}}
    assert bm25.parse_doc_ids(response) == ["b", "a"]
    assert bm25.parse_doc_ids({"hits": {"hits": []}}) == []


def test_subset_gets_its_own_index_and_output(tmp_path: Path):
    ids = tmp_path / "Subset-50k.txt"
    ids.write_text("d1\nd2\n\nd2\n")
    assert bm25.read_subset(ids) == {"d1", "d2"}
    assert bm25.index_name(ids) == f"{bm25.index_name(None)}-subset-50k"
    assert bm25.output_path(ids) != bm25.output_path(None)


@pytest.fixture
def throwaway_index():
    client = OpenSearch(hosts=[load_config().bm25.url], timeout=30)
    if not client.ping():
        pytest.skip("OpenSearch is not running")
    name = f"test-bm25-{uuid.uuid4().hex}"
    yield client, name
    client.indices.delete(index=name, ignore_unavailable=True)


def test_index_then_search(throwaway_index):
    client, name = throwaway_index
    assert bm25.build_index(client, name, DOCS, expected=3) == 3

    # A complete index is skipped, so the documents are never read again.
    assert bm25.build_index(client, name, iter([]), expected=3) == 3
    with pytest.raises(SystemExit, match="--recreate"):
        bm25.build_index(client, name, DOCS, expected=4)

    question = Question(
        question_id="q1", question_type="basic", sources=("slack",),
        question="What is the burst quota?", gold_doc_ids=("d1",),
        gold_answer="40 nodes", answer_facts=(),
    )  # fmt: skip
    [result] = bm25.search(client, name, [question], k=10)
    assert result.question_id == "q1"
    assert result.doc_ids == ["d1", "d3"]
    assert result.latency_ms is not None and result.latency_ms > 0

    assert bm25.build_index(client, name, DOCS[:1], expected=1, recreate=True) == 1
