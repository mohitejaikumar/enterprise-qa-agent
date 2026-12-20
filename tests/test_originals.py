import io
import json
import tarfile

import duckdb

from enterprise_qa import originals


def add(tar: tarfile.TarFile, name: str, body: str) -> None:
    info = tarfile.TarInfo(f"EnterpriseRAG-Bench-abc/{name}")
    info.size = len(body.encode())
    tar.addfile(info, io.BytesIO(body.encode()))


def test_only_documents_are_taken_from_the_archive(tmp_path):
    archive = tmp_path / "repo.tar.gz"
    page = json.dumps({"dataset_doc_uuid": "dsid_b", "title": "Ops – runbook"})
    chat = json.dumps({"dataset_doc_uuid": "dsid_a", "title": "general"})
    with tarfile.open(archive, "w:gz") as tar:
        add(tar, "generated_data/sources/confluence/ops/runbook.json", page)
        add(tar, "generated_data/sources/slack/general/1.json", chat)
        add(tar, "generated_data/sources/slack/agents.md", "how the data was made")
        add(tar, "generated_data/company_overview.md", "the mission statement is ...")
        add(tar, "questions.json", "{}")

    out = tmp_path / "originals.parquet"
    assert originals.write_parquet(originals.read_archive(archive), out) == 2
    rows = duckdb.execute("select doc_id, source, path, raw from read_parquet(?)", [str(out)])
    assert rows.fetchall() == [
        ("dsid_a", "slack", "slack/general/1.json", chat),
        ("dsid_b", "confluence", "confluence/ops/runbook.json", page),
    ]
