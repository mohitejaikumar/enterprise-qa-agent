import json

from enterprise_qa.full_retrieval_eval import MAX_QUERIES, parse_queries, rewrite_request


def test_parse_queries_drops_blanks_copies_and_extras() -> None:
    reply = json.dumps({"queries": ["  Redwood   vendor renewal burst ", "", "What is X?",
                                    "redwood vendor renewal burst", "b", "c", "d"]})  # fmt: skip
    assert parse_queries(reply, "what is x?") == ["Redwood vendor renewal burst", "b", "c"]
    assert MAX_QUERIES == 3


def test_rewrite_request_sends_the_question_alone() -> None:
    request = rewrite_request("Which cap applies?", "claude-haiku-5-5", "low")
    assert request["messages"] == [{"role": "user", "content": "Which cap applies?"}]
    assert request["output_config"]["format"]["type"] == "json_schema"
