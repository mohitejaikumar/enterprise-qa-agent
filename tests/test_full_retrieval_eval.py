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


def test_weighted_fusion_gives_the_question_half_the_vote() -> None:
    from enterprise_qa.full_retrieval_eval import fused_lists

    # two rewrites: unweighted, "b" (both rewrites) beats "a" (the question alone);
    # weighted, the question's lists count twice, so "a" beats "b" and "c"
    assert fused_lists([["a"], ["a"], ["b"], ["b"], ["b"], ["b"]], 2, weighted=False)[0] == "b"
    assert fused_lists([["a"], ["a"], ["b"], ["c"], ["b"], ["c"]], 2, weighted=True)[0] == "a"


def test_hyde_variants_swap_only_the_question_vector_list() -> None:
    from enterprise_qa.full_retrieval_eval import hyde_fused

    lists = {"bm25:q": ["a"], "knn:q": ["q"], "knn:hyde": ["h"], "knn:hyde-query": ["hq"],
             "bm25:r1": ["b"], "knn:r1": ["k"]}  # fmt: skip
    assert set(hyde_fused(lists, "d34")) == {"a", "q", "b", "k"}
    assert set(hyde_fused(lists, "replace")) == {"a", "h", "b", "k"}
    assert set(hyde_fused(lists, "replace-query")) == {"a", "hq", "b", "k"}
    assert set(hyde_fused(lists, "add")) == {"a", "q", "h", "b", "k"}
