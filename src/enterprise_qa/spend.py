"""Append-only log of API spend that refuses calls which could pass a provider's cap.

Usage: check(provider, worst_case_usd) before a paid call, record(...) after it.
"""

import json
from datetime import UTC, datetime
from pathlib import Path


class SpendCapExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, caps_usd: dict[str, float]) -> None:
        self.path = path
        self.caps_usd = caps_usd

    def spent(self, provider: str) -> float:
        if not self.path.exists():
            return 0.0
        entries = (json.loads(line) for line in self.path.read_text().splitlines() if line)
        return sum(e["usd"] for e in entries if e["provider"] == provider)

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
