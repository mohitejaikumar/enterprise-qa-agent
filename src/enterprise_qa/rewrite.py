"""Query rewriting for retrieval (D34, EVALS E38-E41): Claude Haiku writes two or three extra
search queries for a question, each searched like the question itself.

The question's own searches never wait on it in the app: `AsyncRetriever` starts them together
with the rewrite call. If the call fails or its reply cannot be read, the question is searched
alone, as before D34, and the failure is kept in the row's `rewrite_error`.
"""

from __future__ import annotations

import json
import time
from typing import Any

from enterprise_qa.config import load_config

MAX_QUERIES = 3

PROMPT = """\
You turn a question about one company's internal documents (Slack, Gmail, Linear, Jira, GitHub,
Confluence, Google Drive, HubSpot and call transcripts) into search queries for a keyword and
vector search. Write two or three queries:
- one that asks for the same thing in the words a document about it would likely use: the
  technical terms, tool names and phrasing of an engineer, salesperson or support agent;
- if the question asks for several things, one query for each part.
Keep every name, id, number, date, product and customer exactly as written. Each query is under
25 words. Do not answer the question.
"""

SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


def request(question: str, model: str, effort: str) -> dict[str, Any]:
    from enterprise_qa.citing import schema_request

    return schema_request(model, effort, PROMPT, SCHEMA, question, 1_000)


def parse_queries(reply: str, question: str) -> list[str]:
    """Up to MAX_QUERIES distinct queries, without blanks or a copy of the question."""
    seen = {question.strip().lower()}
    out = []
    for q in json.loads(reply)["queries"]:
        text = " ".join(str(q).split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out[:MAX_QUERIES]


def read_reply(message, question: str) -> list[str]:
    if message.stop_reason != "end_turn":
        raise ValueError(f"stop reason {message.stop_reason}")
    return parse_queries("".join(b.text for b in message.content if b.type == "text"), question)


class Rewriter:
    """Blocking rewrite calls, paid through the spend ledger (`retrieve run`, evals)."""

    def __init__(self, run: str = "rewrite") -> None:
        from enterprise_qa.answering import Budget, connect
        from enterprise_qa.spend import Ledger

        config = load_config()
        self.settings = config.answering
        self.price = config.prices[self.settings.model]
        ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        self.budget = Budget(ledger, self.settings.model, self.price, run=run)
        self.client = connect()

    def __call__(self, question: str) -> tuple[list[str], float, str]:
        """(queries, ms, error); on any failure no queries and the error."""
        from enterprise_qa.answering import call_model, worst_case_usd

        body = request(question, self.settings.model, self.settings.effort)
        reserved = worst_case_usd(body, self.price)
        self.budget.reserve(reserved)
        start = time.perf_counter()
        try:
            message, _ = call_model(self.client, body)
        except Exception as e:  # noqa: BLE001 - search the question alone
            self.budget.release(reserved)
            return [], (time.perf_counter() - start) * 1000, f"{type(e).__name__}: {e}"
        self.budget.settle(reserved, message.usage)
        ms = (time.perf_counter() - start) * 1000
        try:
            return read_reply(message, question), ms, ""
        except (ValueError, KeyError, TypeError) as e:
            return [], ms, str(e)


class AsyncRewriter:
    """The same call without blocking, for the app."""

    def __init__(self, run: str = "app rewrite") -> None:
        from enterprise_qa.answering import Budget, connect_async
        from enterprise_qa.spend import Ledger

        config = load_config()
        self.settings = config.answering
        self.price = config.prices[self.settings.model]
        ledger = Ledger(config.spend.ledger, config.spend.caps_usd)
        self.budget = Budget(ledger, self.settings.model, self.price, run=run)
        self.client = connect_async()

    async def __call__(self, question: str) -> tuple[list[str], float, str]:
        from enterprise_qa.answering import worst_case_usd

        body = request(question, self.settings.model, self.settings.effort)
        reserved = worst_case_usd(body, self.price)
        self.budget.reserve(reserved)
        start = time.perf_counter()
        try:
            message = await self.client.messages.create(**body)
        except Exception as e:  # noqa: BLE001 - search the question alone
            self.budget.release(reserved)
            return [], (time.perf_counter() - start) * 1000, f"{type(e).__name__}: {e}"
        self.budget.settle(reserved, message.usage)
        ms = (time.perf_counter() - start) * 1000
        try:
            return read_reply(message, question), ms, ""
        except (ValueError, KeyError, TypeError) as e:
            return [], ms, str(e)
