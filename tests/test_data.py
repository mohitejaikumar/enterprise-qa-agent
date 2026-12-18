import pytest

from enterprise_qa.config import load_config
from enterprise_qa.data import iter_documents, load_questions

needs_questions = pytest.mark.skipif(
    not load_config().paths.questions.exists(), reason="questions file not downloaded"
)
needs_documents = pytest.mark.skipif(
    not load_config().paths.documents.exists(), reason="documents file (1.4 GB) not downloaded"
)


@needs_questions
def test_questions_load_with_labels():
    questions = load_questions()
    assert len(questions) == 500
    unlabelled = {q.question_type for q in questions if not q.gold_doc_ids}
    assert unlabelled == {"high_level", "info_not_found"}


@needs_questions
def test_gold_ids_are_distinct_per_question():
    assert all(len(q.gold_doc_ids) == len(set(q.gold_doc_ids)) for q in load_questions())


@needs_questions
@needs_documents
def test_documents_stream_one_per_id_without_losing_text():
    docs = {}
    count = 0
    for doc in iter_documents():
        count += 1
        docs[doc.doc_id] = doc
    assert count == len(docs) == 511_958

    both_tickets = docs["dsid_6df52fdb96ae4edcb76464738bca3340"].content
    assert "Cleanup stale test instances and grant access for infra-eco team\n" in both_tickets
    assert "(archived volumes)" in both_tickets

    gold = {doc_id for q in load_questions() for doc_id in q.gold_doc_ids}
    assert gold <= docs.keys()
