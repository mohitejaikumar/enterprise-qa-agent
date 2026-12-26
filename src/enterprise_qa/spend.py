"""Append-only log of API spend that refuses calls which could pass a provider's cap.

Usage: check(provider, worst_case_usd) before a paid call, record(...) after it.
"""

import json
import threading
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path


class SpendCapExceeded(RuntimeError):
    pass


class Ledger:
    """Totals are kept up to date by reading only the lines added since the last read, so a
    check costs microseconds instead of a scan of the whole file. Other processes may append
    to the same file; their lines are read too."""

    def __init__(self, path: Path, caps_usd: dict[str, float]) -> None:
        self.path = path
        self.caps_usd = caps_usd
        self._offset = 0
        self._usd: defaultdict[str, float] = defaultdict(float)  # by provider
        self._tokens: defaultdict[str, int] = defaultdict(int)  # input tokens by model
        self._lock = threading.Lock()

    def _refresh(self) -> None:
        with self._lock:
            if not self.path.exists() or self.path.stat().st_size < self._offset:
                self._offset = 0  # gone or cut short: count again (the ledger is append-only)
                self._usd.clear()
                self._tokens.clear()
            if not self.path.exists():
                return
            with self.path.open("rb") as f:
                f.seek(self._offset)
                data = f.read()
            end = data.rfind(b"\n") + 1  # a line still being written is read next time
            for line in data[:end].splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._usd[entry["provider"]] += entry["usd"]
                    self._tokens[entry["model"]] += entry["input_tokens"]
            self._offset += end

    def spent(self, provider: str) -> float:
        self._refresh()
        return self._usd[provider]

    def input_tokens(self, model: str) -> int:
        """Input tokens recorded for one model, which counts free-tier use."""
        self._refresh()
        return self._tokens[model]

    def check(self, provider: str, worst_case_usd: float) -> None:
        if provider not in self.caps_usd:
            raise SpendCapExceeded(f"no spend cap configured for {provider!r}")
        spent, cap = self.spent(provider), self.caps_usd[provider]
        if spent + worst_case_usd > cap:
            raise SpendCapExceeded(
                f"{provider}: ${spent:.2f} spent + ${worst_case_usd:.2f} planned > ${cap:.2f} cap"
            )

    def record(
        self, *, provider: str, model: str, run: str, input_tokens: int, output_tokens: int,
        usd: float,
    ) -> None:  # fmt: skip
        if usd < 0:
            raise ValueError("usd must not be negative")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "provider": provider, "model": model, "run": run,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "usd": usd,
        }  # fmt: skip
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")


def paid_tokens(used: int, tokens: int, free: int) -> int:
    """Tokens of the next call that fall past the free allowance, given `used` before it.

    Only this call's share counts: charging `used + tokens - free` each time would bill every
    earlier paid token again on every call.
    """
    return max(0, used + tokens - free) - max(0, used - free)
