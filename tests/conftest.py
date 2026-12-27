import os

import pytest

# Tracing is on in config.toml (Langfuse Cloud). Importing the server sets it up, so this must
# run before any test module is imported: no test may export spans to a real service.
os.environ["QA_TRACE"] = "0"

from enterprise_qa import retries


@pytest.fixture(autouse=True)
def _retries_to_tmp(tmp_path, monkeypatch):
    """Tests that retry must not write to the real retry log, which load tests read."""
    monkeypatch.setattr(retries, "log_path", lambda: tmp_path / "retries.jsonl")
