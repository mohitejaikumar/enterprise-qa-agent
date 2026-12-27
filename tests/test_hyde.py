from types import SimpleNamespace

import pytest

from enterprise_qa.hyde import read_reply, request


def reply(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


def test_request_sends_the_question_alone_without_a_schema() -> None:
    body = request("Which cap applies?", "claude-haiku-5-5", "low")
    assert body["messages"] == [{"role": "user", "content": "Which cap applies?"}]
    assert "format" not in body["output_config"]


def test_read_reply_joins_whitespace_and_refuses_cut_or_empty_replies() -> None:
    assert read_reply(reply("  Ticket  RED-12:\n cap is 40 rps ")) == "Ticket RED-12: cap is 40 rps"
    with pytest.raises(ValueError):
        read_reply(reply("half a passage", "max_tokens"))
    with pytest.raises(ValueError):
        read_reply(reply("   "))
