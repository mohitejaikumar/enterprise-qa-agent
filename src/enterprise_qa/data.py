"""Load the benchmark's documents and questions as typed objects."""

from collections.abc import Iterator

import duckdb

from enterprise_qa.config import load_config
from enterprise_qa.schemas import Document, Question


def load_questions() -> list[Question]:
    rows = duckdb.execute(
        """select question_id, question_type, source_types, question,
                  expected_doc_ids, gold_answer, answer_facts
           from read_parquet(?) order by question_id""",
        [str(load_config().paths.questions)],
    ).fetchall()
    return [
        Question(
            question_id=r[0], question_type=r[1], sources=r[2], question=r[3],
            gold_doc_ids=tuple(dict.fromkeys(r[4])),  # one question repeats an id
            gold_answer=r[5], answer_facts=r[6],
        )
        for r in rows
    ]  # fmt: skip


def iter_documents(batch_size: int = 5_000) -> Iterator[Document]:
    """Stream the corpus, one document per doc_id.

    Four ids in the raw file are each shared by two different documents, and one question
    needs both documents of its pair. Such documents are merged so no text is lost.
    """
    path = str(load_config().paths.documents)
    shared: dict[str, list[tuple[str, str]]] = {}
    for doc_id, title, content in duckdb.execute(
        """select doc_id, title, content from read_parquet($path)
           where doc_id in (select doc_id from read_parquet($path)
                            group by doc_id having count(*) > 1)""",
        {"path": path},
    ).fetchall():
        shared.setdefault(doc_id, []).append((title, content))

    cursor = duckdb.connect().execute(
        "select doc_id, source_type, title, content from read_parquet(?)", [path]
    )
    merged: set[str] = set()
    while rows := cursor.fetchmany(batch_size):
        for doc_id, source, title, content in rows:
            if doc_id in shared:
                if doc_id in merged:
                    continue
                merged.add(doc_id)
                title = " / ".join(t for t, _ in shared[doc_id])
                content = "\n\n".join(f"{t}\n\n{c}" for t, c in shared[doc_id])
            yield Document(doc_id=doc_id, source=source, title=title, content=content)
