import pytest

from enterprise_qa import retries


@pytest.fixture(autouse=True)
def _retries_to_tmp(tmp_path, monkeypatch):
    """Tests that retry must not write to the real retry log, which load tests read."""
    monkeypatch.setattr(retries, "log_path", lambda: tmp_path / "retries.jsonl")
