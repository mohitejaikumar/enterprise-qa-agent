import asyncio
from types import SimpleNamespace

from enterprise_qa.retrieve import AsyncRetriever, stack_tag
from enterprise_qa.rewrite import parse_queries, read_reply


def test_stack_tag_keeps_the_old_file_names() -> None:
    assert stack_tag(False, 100) == ""
    assert stack_tag(True, 300) == "-rewrite-rerank300"
    assert stack_tag(False, 300) == "-rerank300"


def test_read_reply_refuses_a_cut_reply() -> None:
    text = SimpleNamespace(type="text", text='{"queries": ["a b"]}')
    ok = SimpleNamespace(stop_reason="end_turn", content=[text])
    assert read_reply(ok, "q") == ["a b"]
    cut = SimpleNamespace(stop_reason="max_tokens", content=[text])
    try:
        read_reply(cut, "q")
    except ValueError:
        return
    raise AssertionError("a cut reply must not be used")


def test_parse_queries_keeps_at_most_three() -> None:
    assert parse_queries('{"queries": ["a", "b", "c", "d"]}', "x") == ["a", "b", "c"]


def test_async_search_fuses_the_question_and_its_rewrites() -> None:
    fast = AsyncRetriever.__new__(AsyncRetriever)
    chunk = SimpleNamespace(doc_id="d", titled="t")
    fast.chunks = {c: chunk for c in ("q1", "r1", "r2")}
    fast.heads = {"d": "Source: Slack"}
    fast.depth = 300
    fast.scope = lambda user: None
    fast.bodies = lambda text, vector, scope: ("kw", {"text": text}, {"text": text})
    fast.vector = "vec"
    seen = []

    async def rewriter(question):
        return ["rewrite one"], 5.0, ""

    async def embed(text):
        seen.append(text)
        return None

    async def ids(index, body):
        return ["q1"] if body["text"] == "the question" else ["r1", "r2"]

    async def rerank(question, texts):
        assert question == "the question"
        return [0.0, 1.0, 0.5][: len(texts)]

    fast.rewriter, fast.embed, fast._ids, fast.rerank = rewriter, embed, ids, rerank
    fast.scorer = None
    order, ms, _ = asyncio.run(fast.search("the question"))
    assert sorted(seen) == ["rewrite one", "the question"]
    assert set(order) == {"q1", "r1", "r2"} and ms["rewrite"] == 5.0
