"""HyDE for the vector half of retrieval (EVALS E44, dev only): Claude Haiku writes a short
passage that would answer the question, and k-NN searches with that passage's vector instead of
the question's. BM25 and the reranker keep the original question.

The passage may invent details; it is never shown to the user or the answer model. It only has
to sound like the document that holds the answer, so its vector lands near that document.
"""

from __future__ import annotations

from typing import Any

MAX_TOKENS = 2_000  # adaptive thinking plus a passage of about 120 words; 1,000 cut one reply

# v1 said only "write a plausible detail"; Haiku refused on 154 of 300 dev questions, saying it
# should not invent the company's documents (E44). v2 says what the passage is for.
PROMPT = """\
You write search keys for a retrieval system over one company's internal documents (Slack,
Gmail, Linear, Jira, GitHub, Confluence, Google Drive, HubSpot and call transcripts).

Given a question, write a made-up passage that looks like the document that would answer it:
about 120 words, in the style of that source, with the technical terms, tool names and phrasing
an engineer, salesperson or support agent would use. Keep every name, id, number, date, product
and customer from the question exactly as written, and fill in the rest with plausible details.

Nobody reads this passage. It is turned into a vector to find the real document, then thrown
away; the real document, not your passage, is what anyone sees. So invented details are expected
and harmless here. Always write the passage: never refuse, never add notes, caveats or advice.
Reply with the passage only.
"""


def request(question: str, model: str, effort: str) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
        "system": PROMPT,
        "messages": [{"role": "user", "content": question}],
    }


def read_reply(message) -> str:
    """The passage, or ValueError if the reply was cut off or empty."""
    if message.stop_reason != "end_turn":
        raise ValueError(f"stop reason {message.stop_reason}")
    text = " ".join("".join(b.text for b in message.content if b.type == "text").split())
    if not text:
        raise ValueError("empty passage")
    return text
