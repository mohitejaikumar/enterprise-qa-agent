import asyncio
import uuid
from datetime import UTC, datetime

import numpy as np
import pytest
from opensearchpy import OpenSearch

from enterprise_qa import acl
from enterprise_qa.acl import (
    EVERYONE,
    AclFile,
    PermissionLeak,
    Permissions,
    UnknownUser,
    derive,
    person_id,
)
from enterprise_qa.bm25 import search_body
from enterprise_qa.chunk_eval import DEPTH
from enterprise_qa.config import AclRules, load_config
from enterprise_qa.parsing.base import Block, ParsedDocument
from enterprise_qa.retrieve import AsyncRetriever, Retriever
from enterprise_qa.stack_eval import EF_SEARCH

RULES = AclRules(
    private_slack_channels=["eng-security"],
    private_repos=["redwood-private-installer"],
    public_drives=["company"],
    public_call_folders=["all-hands"],
)


def doc(doc_id, source, path, people=(), **fields) -> ParsedDocument:
    return ParsedDocument(
        doc_id=doc_id, source=source, title=doc_id, path=path,
        blocks=(Block(kind="message", text="text", author=people[0] if people else None),),
        author=people[0] if people else None, people=tuple(people),
        created_at=datetime(2026, 1, 1, tzinfo=UTC), fields=fields,
    )  # fmt: skip


DOCS = [
    doc("pub", "slack", "slack/random/1.json", ["Maya (CS)", "deploy-bot"]),
    doc("sec", "slack", "slack/eng-security/1.json", ["Ben Carter", "Priya Rao"]),
    doc("sec2", "slack", "slack/eng-security/2.json", ["Omar Haddad"]),
    doc("mail", "gmail", "gmail/ben_carter/1.json",
        ["Sandra Lee <sandra.lee@aurelia.com>", "Priya Rao <priya.rao@redwood.ai>"]),
    doc("ticket", "jira", "jira/customer-support/SUP-1.json", ["Diego Alvarez"]),
    doc("page", "confluence", "confluence/finance-and-legal/p.json", ["Elena Rossi"],
        confidentiality="restricted (finance)"),
    doc("open", "confluence", "confluence/eng-sre/p.json", ["Rafael Mendes"],
        confidentiality="internal"),
    doc("pr", "github", "github/redwood-private-installer/pr-1.json", ["Aditi Shah"]),
    doc("pr2", "github", "github/redwood/pr-2.json", ["Kevin Osei"]),
    doc("mine", "google_drive", "google_drive/users/notes.json", ["Ava Singh", "Rafael Kim"]),
    doc("drive", "google_drive", "google_drive/shared_drives/company/handbook/h.json", ["Ivy"]),
    doc("call", "fireflies", "fireflies/sales-calls/c.json", ["Maya Patel (AE)", "Lena (CISO)"]),
    doc("allhands", "fireflies", "fireflies/all-hands/a.json", ["CEO"]),
    doc("crm", "hubspot", "hubspot/acme.json", ["Alex Chen"]),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Ben Carter <ben.carter@redwood.ai>", "ben-carter"),
        ("ben_carter", "ben-carter"),
        ("Ben Carter (SRE)", "ben-carter"),
        ("Liam O'Connor", "liam-oconnor"),
        ("grace_oconnor", "grace-oconnor"),
        ("<maya.chen@redwoodinference.com>", "maya-chen"),
        ("Sandra Lee <sandra.lee@aurelia.com>", None),  # a customer
        ("procurements@aurelia.com", None),
        ("deploy-bot", None),
        ("CalendarBot", None),
        ("  ", None),
    ],
)
def test_person_ids_merge_spellings_and_drop_bots_and_outsiders(name, expected):
    assert person_id(name, RULES) == expected


@pytest.fixture
def derived() -> AclFile:
    return derive(DOCS, RULES)


def test_each_source_gets_its_rule(derived):
    docs = derived.docs
    assert docs["pub"] == [EVERYONE]
    assert docs["sec"] == docs["sec2"] == ["group:slack/eng-security"]
    assert docs["mail"] == ["user:ben-carter", "user:priya-rao"]  # owner, then insiders only
    assert docs["ticket"] == ["group:jira/customer-support"]
    assert docs["page"] == ["group:confluence/finance-and-legal"]
    assert docs["open"] == [EVERYONE]
    assert docs["pr"] == ["group:github/redwood-private-installer"]
    assert docs["pr2"] == [EVERYONE]
    assert docs["mine"] == ["user:ava-singh", "user:rafael-kim"]
    assert docs["drive"] == [EVERYONE]
    assert docs["call"] == ["user:maya-patel", "user:lena"]
    assert docs["allhands"] == [EVERYONE]
    assert docs["crm"] == ["group:hubspot/(root)"]
    assert derived.groups["group:slack/eng-security"] == ["ben-carter", "omar-haddad", "priya-rao"]
    assert set(derived.rules) == set(docs) and "sandra-lee" not in derived.users


def test_the_version_changes_with_the_acl(derived):
    assert derive(DOCS, RULES).version == derived.version
    rules = RULES.model_copy(update={"private_slack_channels": []})
    assert derive(DOCS, rules).version != derived.version


CHUNK_DOCS = {f"{d.doc_id}#{i}": d.doc_id for d in DOCS for i in range(2)}


@pytest.fixture
def perms(derived) -> Permissions:
    return Permissions(derived, CHUNK_DOCS)


def test_a_user_reads_public_docs_their_groups_and_their_own(perms):
    ben = perms.docs(perms.principals("ben-carter"))
    assert {"pub", "sec", "sec2", "mail", "open", "pr2", "drive", "allhands"} == ben
    omar = perms.docs(perms.principals("omar-haddad"))
    assert "sec" in omar and "mail" not in omar  # a group member, not a correspondent


def test_an_unknown_user_is_refused_not_given_everyone(perms):
    with pytest.raises(UnknownUser):
        perms.principals("mallory")


def test_filters_name_principals_and_the_shorter_id_list(perms):
    scope = perms.scope("priya-rao")
    assert scope.keyword_filter == {"terms": {"acl": sorted(scope.principals)}}
    allowed = {c for c, d in CHUNK_DOCS.items() if d in scope.docs}
    vector = scope.vector_filter
    if "ids" in vector:
        assert set(vector["ids"]["values"]) == allowed
    else:
        assert set(vector["bool"]["must_not"]["ids"]["values"]) == set(CHUNK_DOCS) - allowed
    narrow = perms.scope_of(frozenset({"group:jira/customer-support"}))
    assert narrow.vector_filter == {"ids": {"values": ["ticket#0", "ticket#1"]}}
    production = Permissions(perms.acl, CHUNK_DOCS, vector_field=True).scope("priya-rao")
    assert production.vector_filter == production.keyword_filter


def test_the_final_check_fails_closed(perms):
    scope = perms.scope("ivy")
    scope.check(["pub#0", "open#1"], CHUNK_DOCS)
    with pytest.raises(PermissionLeak, match="1 forbidden"):
        scope.check(["pub#0", "sec#0"], CHUNK_DOCS)


# ---------------------------------------------------------------- the Retriever's request bodies


class Bare(Retriever):
    """A Retriever without clients, for its request bodies."""

    def __init__(self, perms=None) -> None:
        self.keyword, self.vector = "chunks-x-meta", "vectors-x"
        self.permissions = perms


def test_with_no_user_the_bodies_are_exactly_the_evaluated_ones():
    vector = np.array([0.5, 0.5], dtype=np.float32)
    keyword, bm25, knn = Bare().bodies("what is the quota?", vector, Bare().scope(None))
    assert keyword == "chunks-x-meta"
    assert bm25 == search_body("what is the quota?", DEPTH)
    assert knn == {
        "size": DEPTH,
        "_source": False,
        "query": {
            "knn": {
                "embedding": {
                    "vector": [0.5, 0.5],
                    "k": DEPTH,
                    "method_parameters": {"ef_search": EF_SEARCH},
                }
            }
        },
    }


def test_with_a_user_both_searches_are_filtered_inside_the_query(perms):
    retriever = Bare(perms)
    scope = retriever.scope("ben-carter")
    keyword, bm25, knn = retriever.bodies("quota", np.zeros(2, dtype=np.float32), scope)
    assert keyword == "chunks-x-meta-acl"
    assert bm25["query"]["bool"]["must"] == search_body("quota", DEPTH)["query"]
    assert bm25["query"]["bool"]["filter"] == scope.keyword_filter
    assert knn["query"]["knn"]["embedding"]["filter"] == scope.vector_filter
    assert bm25["size"] == knn["size"] == DEPTH  # the same depth, so no fewer than k


def test_a_filtered_knn_search_walks_a_wider_beam(perms):
    retriever = Bare(perms)
    scope = retriever.scope("ben-carter")
    _, _, knn = retriever.bodies("quota", np.zeros(2, dtype=np.float32), scope)
    params = knn["query"]["knn"]["embedding"]["method_parameters"]
    assert params == {"ef_search": load_config().acl.filtered_ef_search}
    assert params["ef_search"] > EF_SEARCH  # E36: a filter thins the beam at 400


# ---------------------------------------------------------------- OpenSearch, throwaway indices


@pytest.fixture
def opensearch():
    client = OpenSearch(hosts=[load_config().bm25.url], timeout=60)
    if not client.ping():
        pytest.skip("OpenSearch is not running")
    names = [f"test-acl-{uuid.uuid4().hex}" for _ in range(2)]
    yield client, names
    for name in names:
        client.indices.delete(index=name, ignore_unavailable=True)


def test_prefiltering_returns_k_permitted_chunks_where_postfiltering_runs_dry(opensearch, perms):
    """20 forbidden chunks are the nearest; a post-filter of the top 10 finds nothing."""
    client, (keyword, vector) = opensearch
    rng = np.random.default_rng(0)
    query = np.ones(8, dtype=np.float32) / np.sqrt(8)
    docs = {f"sec#{i}": "sec" for i in range(20)} | {f"pub#{i}": "pub" for i in range(40)}
    client.indices.create(index=keyword, body={"mappings": {"properties": {
        "text": {"type": "text"}, "acl": {"type": "keyword"}}}})  # fmt: skip
    client.indices.create(index=vector, body={
        "settings": {"index": {"knn": True}},
        "mappings": {"properties": {"acl": {"type": "keyword"}, "embedding": {
            "type": "knn_vector", "dimension": 8, "method": {"name": "hnsw", "engine": "faiss",
                                                             "space_type": "innerproduct"}}}},
    })  # fmt: skip
    for chunk, d in docs.items():
        noise = rng.normal(0, 0.05 if d == "sec" else 0.6, 8)
        v = (query + noise) / np.linalg.norm(query + noise)
        text = "quota secret" if d == "sec" else "quota"
        client.index(index=keyword, id=chunk, body={"text": text, "acl": perms.acl.docs[d]})
        client.index(index=vector, id=chunk, body={"embedding": v.tolist(),
                                                   "acl": perms.acl.docs[d]})  # fmt: skip
    client.indices.refresh(index=f"{keyword},{vector}")
    outsider = Permissions(perms.acl, docs).scope("ivy")
    insider = Permissions(perms.acl, docs).scope("ben-carter")

    def knn(scope, field: bool) -> list[str]:
        spec = {"vector": query.tolist(), "k": 10}
        if scope is not None:
            spec["filter"] = scope.keyword_filter if field else scope.vector_filter
        body = {"size": 10, "_source": False, "query": {"knn": {"embedding": spec}}}
        return [h["_id"] for h in client.search(index=vector, body=body)["hits"]["hits"]]

    plain = knn(None, field=False)
    assert all(docs[c] == "sec" for c in plain)  # unfiltered: all forbidden
    assert [c for c in plain if docs[c] in outsider.docs] == []  # post-filter: nothing left
    for field in (True, False):  # the acl field (production) and the id list (here)
        found = knn(outsider, field)
        assert len(found) == 10 and all(docs[c] == "pub" for c in found)
        assert all(docs[c] == "sec" for c in knn(insider, field))
    body = {"size": 50, "query": acl.with_filter({"match": {"text": "secret quota"}},
                                                  outsider.keyword_filter)}  # fmt: skip
    hits = [h["_id"] for h in client.search(index=keyword, body=body)["hits"]["hits"]]
    assert len(hits) == 40 and all(docs[c] == "pub" for c in hits)
    nobody = Permissions(perms.acl, docs).scope_of(frozenset())
    assert knn(nobody, field=True) == knn(nobody, field=False) == []


# ---------------------------------------------------------------- the real side index, if built


@pytest.fixture(scope="module")
def real():
    """The app's Retriever on the subset, without its paid clients. Skipped if not built."""
    client = OpenSearch(hosts=[load_config().bm25.url], timeout=60)
    if not client.ping() or not acl.path().exists():
        pytest.skip("OpenSearch or the ACL file is missing")
    if not client.indices.exists(index="chunks-blocks-400-extras-meta-acl"):
        pytest.skip("the ACL side index is not built")
    import enterprise_qa.retrieve as retrieve

    patch = pytest.MonkeyPatch()
    patch.setattr(retrieve, "embedder", lambda model: None)
    patch.setattr(retrieve, "reranker", lambda name: None)
    patch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    retriever = retrieve.Retriever()
    patch.undo()
    from enterprise_qa.embed_eval import MODELS, subset_vectors_path

    model = MODELS[load_config().embedding.model]
    path = subset_vectors_path(model).with_name(f"blocks-400-extras--{model.name}.npy")
    vectors = np.load(path, mmap_mode="r")
    rows = {c: i for i, c in enumerate(retriever.chunks)}
    return retriever, vectors, rows


def test_a_private_chunks_own_text_and_vector_stay_hidden_from_outsiders(real):
    retriever, vectors, rows = real
    a = acl.load()
    retriever.scope(a.users[0])
    perms = retriever.permissions
    private = sorted(c for c, ch in retriever.chunks.items() if EVERYONE not in a.docs[ch.doc_id])
    for chunk_id in private[:: len(private) // 5][:5]:
        chunk = retriever.chunks[chunk_id]
        text, vector = chunk.text[:2_000], np.asarray(vectors[rows[chunk_id]])
        assert chunk_id in retriever.ranked(text, vector, None)[:5]  # the attack works unfiltered
        readers = set(a.docs[chunk.doc_id])
        outsider = next(u for u in a.users if not perms.principals(u) & readers)
        found = retriever.ranked(text, vector, retriever.scope(outsider))
        assert found and chunk.doc_id not in {retriever.chunks[c].doc_id for c in found}
        insider = next(u for u in a.users if perms.principals(u) & readers)
        assert chunk_id in retriever.ranked(text, vector, retriever.scope(insider))[:5]


def test_async_search_filters_the_same_way(real):
    retriever, vectors, rows = real
    a = acl.load()
    fast = AsyncRetriever.__new__(AsyncRetriever)
    fast.chunks, fast.heads = retriever.chunks, retriever.heads
    fast.keyword, fast.vector = retriever.keyword, retriever.vector
    fast.scope, fast.bodies = retriever.scope, retriever.bodies
    fast.scorer = None
    fast.rewriter, fast.depth = None, 100  # the stack before D34: one query, top 100 reranked
    import httpx

    chunk_id = next(c for c, ch in retriever.chunks.items() if EVERYONE not in a.docs[ch.doc_id])
    text, vector = retriever.chunks[chunk_id].text[:2_000], np.asarray(vectors[rows[chunk_id]])
    retriever.scope(a.users[0])
    perms = retriever.permissions
    doc = retriever.chunks[chunk_id].doc_id
    outsider = next(u for u in a.users if not perms.principals(u) & set(a.docs[doc]))

    async def embed(_):
        return vector

    async def rerank(_, texts):
        return [0.0] * len(texts)

    async def go():
        fast.opensearch = httpx.AsyncClient(base_url=load_config().bm25.url, timeout=120)
        fast.embed, fast.rerank = embed, rerank
        try:
            return await fast.search(text, user=outsider)
        finally:
            await fast.opensearch.aclose()

    order, ms, _ = asyncio.run(go())
    assert "acl" in ms and order
    assert doc not in {retriever.chunks[c].doc_id for c in order}
    assert order == retriever.ranked(text, vector, retriever.scope(outsider))


def test_the_document_endpoint_hides_forbidden_documents(perms, monkeypatch):
    from types import SimpleNamespace

    from fastapi import HTTPException

    from enterprise_qa import server
    from enterprise_qa.chunking import Chunk

    chunks = {f"{d}#0": Chunk(chunk_id=f"{d}#0", doc_id=d, title=d, text="t", tokens=1)
              for d in ("sec", "pub")}  # fmt: skip
    fake = SimpleNamespace(chunks=chunks, heads={}, scope=perms.scope)
    monkeypatch.setattr(
        server, "state", {"pipeline": fake, "by_doc": {d: [f"{d}#0"] for d in ("sec", "pub")}}
    )
    monkeypatch.setattr(server, "acl_enabled", lambda: True)
    assert server.get_doc("sec")["doc_id"] == "sec"  # no user: as before
    assert server.get_doc("sec", user="ben-carter")["doc_id"] == "sec"
    assert server.get_doc("pub", user="ivy")["doc_id"] == "pub"
    with pytest.raises(HTTPException) as hidden:
        server.get_doc("sec", user="ivy")
    assert hidden.value.status_code == 404  # looks missing, so the id reveals nothing
    with pytest.raises(HTTPException) as refused:
        server.get_doc("pub", user="mallory")
    assert refused.value.status_code == 403


def test_permissions_switched_off_refuse_a_named_user(monkeypatch):
    from fastapi import HTTPException
    from pydantic import ValidationError

    from enterprise_qa import server

    monkeypatch.setattr(server, "acl_enabled", lambda: False)
    assert server.Ask(question="How?").user is None  # no user: as before
    with pytest.raises(ValidationError, match="permissions are off"):
        server.Ask(question="How?", user="ben-carter")
    with pytest.raises(HTTPException) as off:
        server.get_doc("sec", user="ben-carter")
    assert off.value.status_code == 400


class FakeIndices:
    def __init__(self, settings: dict) -> None:
        self.settings = settings

    def get_settings(self, index, params):
        return {index: {"settings": self.settings, "defaults": {acl.EXACT_SETTING: "-1"}}}


class FakeClient:
    def __init__(self, settings: dict) -> None:
        self.indices = FakeIndices(settings)


def test_the_exact_search_threshold_is_read_from_the_index_or_its_default():
    assert acl.exact_threshold(FakeClient({}), "v") == -1
    assert acl.exact_threshold(FakeClient({acl.EXACT_SETTING: "20000"}), "v") == 20_000


def test_permissions_refuse_a_vector_index_without_the_configured_threshold():
    with pytest.raises(acl.StaleIndex, match="run `acl index`"):
        acl.connect_permissions(FakeClient({}), "chunks-x-meta", "vectors-x", {})
