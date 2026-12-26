"""Log of every retry after an API turned a request away (429, overloaded, 5xx).

Each retry appends one row to data/logs/retries.jsonl: when, which provider and model, the
status and how long the client waits. A load test reads it to see which rate limit was hit
and when, which the latency numbers alone cannot show. Nothing is written when no call is
retried, so the normal path costs nothing.
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from enterprise_qa.config import ROOT

_lock = threading.Lock()  # retries come from several threads at once under load


def log_path() -> Path:
    return ROOT / "data" / "logs" / "retries.jsonl"


def note(
    provider: str, model: str, status: int | str, wait_s: float, path: Path | None = None
) -> None:
    path = path or log_path()
    row = {
        "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "provider": provider,
        "model": model,
        "status": status,
        "wait_s": round(wait_s, 3),
    }
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
