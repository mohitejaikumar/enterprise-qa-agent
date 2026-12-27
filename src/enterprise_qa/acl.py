"""Per-user permissions applied at retrieval time (D33; measured in E36 and E48).

    uv run python -m enterprise_qa.acl build    # an ACL per document -> data/cache/acl/acl.json
    uv run python -m enterprise_qa.acl index    # the BM25 side index with an `acl` keyword field
    uv run python -m enterprise_qa.acl show USER

EnterpriseRAG-Bench ships no permissions, so `build` derives a synthetic but plausible ACL for
every subset document from its folder and metadata (rules below, lists in config.toml [acl]).

A document's ACL is a list of principals: `everyone`, `user:<id>` or `group:<name>`. A user's
principals are their own `user:<id>`, the groups they belong to, and `everyone`. A chunk is
permitted when its document's ACL shares a principal with the user. Group membership is
expanded at query time, so a change of membership needs no reindex.

| Source | ACL |
| --- | --- |
| Slack | public channel: everyone; private channel: `group:slack/<channel>`, whoever posted in it |
| Gmail | the mailbox owner, the sender and the recipients inside the company |
| Jira, Linear | `group:<source>/<project>`, whoever appears in that project's tickets |
| Confluence | `internal`: everyone; `restricted`: `group:confluence/<space>`, the space's people |
| GitHub | everyone, except private repos: `group:github/<repo>`, its contributors |
| Google Drive | a user's own folder: owner and the people named on it; shared drive: its members |
| HubSpot | `group:hubspot`, everyone named on a CRM record |
| Fireflies | all-hands: everyone; other calls: the company's attendees |

Filtering happens inside both searches, before ranking (Retriever, `user=`):
- BM25 queries the side index `chunks-blocks-400-extras-meta-acl`: the same text as the
  evaluated index plus `acl`, filtered by `terms acl: <the user's principals>`. A filter does
  not change BM25 scores, so permitted chunks keep their unfiltered order.
- k-NN uses OpenSearch's efficient filtering, which walks the HNSW graph with the filter, or
  searches exactly when few chunks pass. In production the filter is the same `terms acl`; a
  copy of the 1.26 GB vector index does not fit on Docker's 16 GB disk here, so the filter names
  the permitted chunk ids instead (or the forbidden ones, whichever list is shorter). It selects
  the same chunks; only the time to build it differs (E36). Filtered k-NN walks the graph at
  `[acl] filtered_ef_search` (1600, not 400): with 70% of chunks forbidden, a 400-wide beam
  held about 110 permitted ones. Below `[acl] exact_below` permitted chunks (20,000) the search
  is exact, through the vector index's `knn.advanced.filtered_exact_search_threshold`, which
  `index` sets. Without it, a 1600-wide walk returns 300 approximate hits for a narrow scope,
  where a 400-wide one fell short of 300 and OpenSearch searched exactly instead (E48).
- After fusion every chunk is checked again in Python; any forbidden chunk raises
  PermissionLeak, so a stale index fails closed instead of showing the text.

With no user, retrieval runs exactly as before: the same indices and request bodies.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from enterprise_qa.config import AclRules, load_config
from enterprise_qa.parsing.base import ParsedDocument

EVERYONE = "everyone"
FIELD = "acl"
KEYWORD_SUFFIX = "-acl"  # the side index is the evaluated keyword index's name plus this


class AclError(RuntimeError):
    """Retrieval for a user cannot be done safely; nothing is returned."""


class UnknownUser(AclError):
    pass


class PermissionLeak(AclError):
    pass


class StaleIndex(AclError):
    pass


class AclFile(BaseModel):
    version: str  # hash of docs and groups; the side index records the one it was built from
    docs: dict[str, list[str]]  # doc_id -> principals
    rules: dict[str, str]  # doc_id -> the rule that set its ACL
    groups: dict[str, list[str]]  # group principal -> user ids
    users: list[str]  # every person the company has: whoever appears in a doc or a group


CORPORA = ("subset", "full")


def path(corpus: str = "subset") -> Path:
    name = "acl.json" if corpus == "subset" else f"acl-{corpus}.json"
    return load_config().paths.cache / "acl" / name


def load(corpus: str = "subset") -> AclFile:
    if not path(corpus).exists():
        raise StaleIndex(
            f"{path(corpus)} is missing: run `python -m enterprise_qa.acl build --corpus {corpus}`"
        )
    return AclFile.model_validate_json(path(corpus).read_text())


def corpus_chunks(corpus: str):
    """The chunks of a corpus and its keyword and vector index names."""
    from enterprise_qa.chunking import load_chunks
    from enterprise_qa.meta_eval import BASE
    from enterprise_qa.stack_eval import PRECISION

    if corpus == "full":
        from enterprise_qa import full_corpus

        return (load_chunks(full_corpus.FULL), full_corpus.keyword_index_name(),
                full_corpus.vector_index_name())  # fmt: skip
    return load_chunks(BASE), f"chunks-{BASE}-meta", f"vectors-{BASE}-{PRECISION}"


# --------------------------------------------------------------------------- derivation

BOT = re.compile(r"bot$|^(noreply|no-reply|notifications?)$")


def person_id(name: str, rules: AclRules) -> str | None:
    """A stable id for a person as the corpus writes them, or None for bots and outsiders.

    "Ben Carter <ben.carter@redwood.ai>", "ben_carter" and "Ben Carter (SRE)" are all
    `ben-carter`. "Maya (CS)" is `maya`: a first name alone cannot be told apart from other
    Mayas, so those people share an id (a limit of the synthetic data, stated in the docs).
    """
    text = name.strip()
    email = re.search(r"<?([\w.+-]+)@([\w.-]+)>?", text)
    if email and rules.company_domain not in email.group(2).lower():
        return None  # a customer or vendor address: not a user of internal search
    display = re.sub(r"<[^>]*>|[\w.+-]+@[\w.-]+", " ", text).strip(" \"'")
    if not display and email:
        display = email.group(1)
    display = re.sub(r"\([^)]*\)", " ", display)
    display = re.sub(r"[._]+", " ", display).lower().replace("'", "").replace("\u2019", "")
    words = re.sub(r"[^\w\s-]", " ", display).split()
    if not words or BOT.search(words[-1]) or BOT.search("".join(words)):
        return None
    return "-".join(words)


@dataclass
class Facts:
    """What the rules read from one parsed document."""

    doc_id: str
    source: str
    folder: str
    people: list[str]
    confidentiality: str = ""
    owner: str | None = None


def folder(doc: ParsedDocument) -> str:
    """The container a document lives in: channel, mailbox, project, space, repo or drive."""
    parts = doc.path.split("/")
    if doc.source == "google_drive":
        if parts[1] == "users":
            return "users"
        return parts[2] if parts[1] == "shared_drives" and len(parts) > 3 else ""
    return parts[1] if len(parts) > 2 else ""


def facts(doc: ParsedDocument, rules: AclRules) -> Facts:
    names = [*doc.people, *(b.author for b in doc.blocks if b.author)]
    people = list(dict.fromkeys(p for n in names if (p := person_id(n, rules))))
    where = folder(doc)
    owner = person_id(where, rules) if doc.source == "gmail" and where else None
    secret = doc.fields.get("confidentiality", "")
    return Facts(doc.doc_id, doc.source, where, people, secret, owner)


def rule(f: Facts, rules: AclRules) -> tuple[str, list[str]]:
    """(rule name, principals) for one document."""
    group = f"group:{f.source}/{f.folder or '(root)'}"
    users = [f"user:{p}" for p in f.people]
    match f.source:
        case "slack":
            if f.folder in rules.private_slack_channels:
                return "slack private channel", [group]
            return "slack public channel", [EVERYONE]
        case "gmail":
            owner = [f"user:{f.owner}"] if f.owner else []
            return "gmail owner and correspondents", list(dict.fromkeys(owner + users))
        case "jira" | "linear":
            return f"{f.source} project members", [group]
        case "confluence":
            if f.confidentiality.lower().startswith("restricted"):
                return "confluence restricted space", [group]
            return "confluence internal page", [EVERYONE]
        case "github":
            if f.folder in rules.private_repos:
                return "github private repo", [group]
            return "github internal repo", [EVERYONE]
        case "google_drive":
            if f.folder == "users":
                return "drive personal, owner and people named", users
            if not f.folder or f.folder in rules.public_drives:
                return "drive company-wide", [EVERYONE]
            return "drive shared, members", [group]
        case "hubspot":
            return "hubspot crm seats", ["group:hubspot/(root)"]
        case "fireflies":
            if f.folder in rules.public_call_folders:
                return "fireflies all-hands", [EVERYONE]
            return "fireflies attendees", users
    return "unknown source, no one", []


def derive(docs: Iterable[ParsedDocument], rules: AclRules) -> AclFile:
    """ACLs and groups for the given documents. Group members are the people of its container."""
    all_facts = [facts(d, rules) for d in docs]
    members: dict[str, set[str]] = defaultdict(set)
    for f in all_facts:
        members[f"group:{f.source}/{f.folder or '(root)'}"].update(f.people)
    acl, why = {}, {}
    for f in all_facts:
        why[f.doc_id], acl[f.doc_id] = rule(f, rules)
    used = {p for principals in acl.values() for p in principals if p.startswith("group:")}
    groups = {g: sorted(members[g]) for g in sorted(used)}
    users = {p.removeprefix("user:") for ps in acl.values() for p in ps if p.startswith("user:")}
    users |= {u for us in groups.values() for u in us}
    users |= {p for f in all_facts for p in f.people}
    body = json.dumps({"docs": acl, "groups": groups}, sort_keys=True)
    version = hashlib.sha256(body.encode()).hexdigest()[:12]
    return AclFile(version=version, docs=acl, rules=why, groups=groups, users=sorted(users))


# --------------------------------------------------------------------------- query time


@dataclass(frozen=True)
class Scope:
    """One user's view of the corpus, as the two searches and the final check need it."""

    principals: frozenset[str]
    keyword_filter: dict[str, Any]
    vector_filter: dict[str, Any]
    docs: frozenset[str] = field(repr=False)

    def check(self, chunk_ids: Sequence[str], chunk_docs: Mapping[str, str]) -> None:
        """Fail closed: a forbidden chunk means the index is out of step with the ACL."""
        bad = [c for c in chunk_ids if chunk_docs[c] not in self.docs]
        if bad:
            raise PermissionLeak(f"{len(bad)} forbidden chunks came back, first {bad[0]}")


def keyword_filter(principals: Iterable[str]) -> dict[str, Any]:
    return {"terms": {FIELD: sorted(principals)}}


def with_filter(query: dict[str, Any], condition: dict[str, Any]) -> dict[str, Any]:
    """A query restricted to what `condition` matches; the scores are the query's alone."""
    return {"bool": {"must": query, "filter": condition}}


class Permissions:
    """The ACL file with indexes for query time: principal -> docs, doc -> chunks."""

    def __init__(self, acl: AclFile, chunk_docs: Mapping[str, str], vector_field: bool = False):
        self.acl, self.chunk_docs = acl, chunk_docs
        self.vector_field = vector_field  # the vector index has `acl` too (production)
        self.users = frozenset(acl.users)
        self.memberships: dict[str, set[str]] = defaultdict(set)
        for group, users in acl.groups.items():
            for user in users:
                self.memberships[user].add(group)
        self.by_principal: dict[str, list[str]] = defaultdict(list)
        for doc_id, principals in acl.docs.items():
            for p in principals:
                self.by_principal[p].append(doc_id)
        self.doc_chunks: dict[str, list[str]] = defaultdict(list)
        for chunk_id, doc_id in chunk_docs.items():
            self.doc_chunks[doc_id].append(chunk_id)
        self.scope_of = lru_cache(maxsize=256)(self._scope)

    def principals(self, user: str) -> frozenset[str]:
        if user not in self.users:
            raise UnknownUser(f"no user {user!r} in the directory")
        return frozenset({EVERYONE, f"user:{user}", *self.memberships[user]})

    def docs(self, principals: Iterable[str]) -> frozenset[str]:
        return frozenset(d for p in principals for d in self.by_principal.get(p, ()))

    def scope(self, user: str) -> Scope:
        return self.scope_of(self.principals(user))

    def _scope(self, principals: frozenset[str]) -> Scope:
        docs = self.docs(principals)
        if self.vector_field:
            vector = keyword_filter(principals)
        else:
            vector = self.ids_filter(docs)
        return Scope(principals, keyword_filter(principals), vector, docs)

    def ids_filter(self, docs: frozenset[str]) -> dict[str, Any]:
        """The permitted chunks by id, or all but the forbidden ones, whichever list is shorter."""
        allowed = [c for d in sorted(docs) for c in self.doc_chunks.get(d, ())]
        if len(allowed) <= len(self.chunk_docs) / 2:
            return {"ids": {"values": allowed}}
        forbidden = [c for c, d in self.chunk_docs.items() if d not in docs]
        return {"bool": {"must_not": {"ids": {"values": forbidden}}}}


def side_index(keyword: str) -> str:
    return f"{keyword}{KEYWORD_SUFFIX}"


def index_version(client, index: str) -> str | None:
    """The ACL version an index was built from, or None if it has no `acl` field."""
    mapping = next(iter(client.indices.get_mapping(index=index).values()))["mappings"]
    if FIELD not in mapping.get("properties", {}):
        return None
    return mapping.get("_meta", {}).get("acl_version")


EXACT_SETTING = "index.knn.advanced.filtered_exact_search_threshold"


def exact_threshold(client, vector: str) -> int:
    """The vector index's threshold for exact filtered search (-1: none, OpenSearch's default)."""
    flat = client.indices.get_settings(
        index=vector, params={"include_defaults": "true", "flat_settings": "true"}
    )
    part = next(iter(flat.values()))
    return int({**part.get("defaults", {}), **part["settings"]}.get(EXACT_SETTING, -1))


def set_exact_threshold(client, vector: str) -> None:
    """Exact k-NN for scopes under `[acl] exact_below` chunks; only filtered queries use it."""
    value = load_config().acl.exact_below
    client.indices.put_settings(index=vector, body={EXACT_SETTING: value})
    print(f"{vector}: {EXACT_SETTING} = {value:,}")


def connect_permissions(
    client, keyword: str, vector: str, chunk_docs: Mapping[str, str], corpus: str = "subset"
):
    """Permissions for the Retriever, after checking that the indices match the ACL file."""
    want = load_config().acl.exact_below
    if (have := exact_threshold(client, vector)) != want:
        raise StaleIndex(
            f"{vector}: exact filtered search below {have}, config {want}: run `acl index`"
        )
    acl = load(corpus)
    side = side_index(keyword)
    if not client.indices.exists(index=side):
        raise StaleIndex(f"{side} is missing: run `acl index --corpus {corpus}`")
    if (built := index_version(client, side)) != acl.version:
        raise StaleIndex(f"{side} was built from ACL {built}, the file is {acl.version}")
    if (count := client.count(index=side)["count"]) != len(chunk_docs):
        raise StaleIndex(f"{side} holds {count:,} chunks, expected {len(chunk_docs):,}")
    vector_version = index_version(client, vector)
    if vector_version not in (None, acl.version):
        raise StaleIndex(f"{vector} was built from ACL {vector_version}, the file is {acl.version}")
    return Permissions(acl, chunk_docs, vector_field=vector_version is not None)


# --------------------------------------------------------------------------- CLI


SHARE_USERS_ALL = 25_000  # up to this many users, every one's share is counted
SHARE_SAMPLE = 2_000  # above it, a seeded sample


def coverage(acl: AclFile, chunk_docs: Mapping[str, str], sources: Mapping[str, str]) -> dict:
    """What `build` reports: rule counts per source, ACL sizes, group sizes, access breadth."""
    by_source: dict[str, Counter] = defaultdict(Counter)
    for doc_id, why in acl.rules.items():
        by_source[sources[doc_id]][why] += 1
    public = sum(EVERYONE in ps for ps in acl.docs.values())
    nobody = [d for d, ps in acl.docs.items() if not ps]
    perms = Permissions(acl, chunk_docs)
    chunk_count = Counter(chunk_docs.values())
    users = acl.users
    if len(users) > SHARE_USERS_ALL:  # the full corpus: 97K users, each a set of ~200K docs
        users = sorted(random.Random(0).sample(users, SHARE_SAMPLE))
    shares = sorted(
        sum(chunk_count[d] for d in perms.docs(perms.principals(u))) / len(chunk_docs)
        for u in users
    )
    sizes = sorted(len(us) for us in acl.groups.values())

    def pct(values: Sequence[float], p: float) -> float:
        return values[min(len(values) - 1, int(p / 100 * len(values)))]

    return {
        "version": acl.version,
        "docs": len(acl.docs),
        "public_docs": public,
        "nobody_docs": len(nobody),
        "users": len(acl.users),
        "groups": len(acl.groups),
        "group_size": {"min": sizes[0], "p50": pct(sizes, 50), "max": sizes[-1]},
        "rules": {s: dict(c.most_common()) for s, c in sorted(by_source.items())},
        "chunk_share_per_user": {f"p{p}": pct(shares, p) for p in (1, 10, 50, 90, 99)}
        | {"min": shares[0], "max": shares[-1], "users": len(users)},
    }


def build(corpus: str = "subset") -> AclFile:
    """An ACL per document of the corpus; on the full corpus groups hold everyone of a container
    across all 512K documents, so its ACL file is separate from the subset's."""
    from enterprise_qa.eval_sets import load_subset
    from enterprise_qa.parsing.run import iter_parsed

    sources: dict[str, str] = {}

    def docs():
        for d in iter_parsed(load_subset() if corpus == "subset" else None):
            sources[d.doc_id] = d.source
            yield d

    acl = derive(docs(), load_config().acl)
    out = path(corpus)
    if out.exists() and load(corpus).version == acl.version:
        print(f"{out} is up to date (version {acl.version})")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(acl.model_dump_json() + "\n")
        print(f"wrote {out} (version {acl.version})")
    chunks, _, _ = corpus_chunks(corpus)
    chunk_docs = {c.chunk_id: c.doc_id for c in chunks}
    report = coverage(acl, chunk_docs, sources)
    name = "coverage.json" if corpus == "subset" else f"coverage-{corpus}.json"
    (out.parent / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return acl


def index(corpus: str = "subset") -> None:
    """The BM25 side index (text plus `acl`, rebuilt if the ACL changed); the vector index's
    exact-search threshold for filtered queries."""
    from opensearchpy.helpers import streaming_bulk

    from enterprise_qa.bm25 import INDEX_BODY, connect
    from enterprise_qa.meta_eval import headers, with_header

    acl = load(corpus)
    chunks, keyword, vector = corpus_chunks(corpus)
    if corpus == "full":
        from enterprise_qa.full_corpus import full_headers

        heads = full_headers()
    else:
        heads = headers()
    client, name = connect(), side_index(keyword)
    set_exact_threshold(client, vector)
    if client.indices.exists(index=name):
        if index_version(client, name) == acl.version and client.count(index=name)["count"] == len(
            chunks
        ):
            print(f"{name} is up to date (ACL {acl.version}, {len(chunks):,} chunks)")
            return
        client.indices.delete(index=name)  # our own side index, never an evaluated one
    mappings = INDEX_BODY["mappings"]
    body = {
        "settings": INDEX_BODY["settings"],
        "mappings": {
            "_meta": {"acl_version": acl.version},
            "properties": {**mappings["properties"], FIELD: {"type": "keyword"}},
        },
    }
    body["settings"] = {"index": {**INDEX_BODY["settings"]["index"], "refresh_interval": "-1"}}
    client.indices.create(index=name, body=body)
    actions = (
        {
            "_index": name,
            "_id": c.chunk_id,
            "_source": {"text": with_header(c, heads), FIELD: acl.docs[c.doc_id]},
        }
        for c in chunks
    )
    for _ in streaming_bulk(client, actions, chunk_size=2_000, request_timeout=600):
        pass  # raises on any failure
    client.indices.put_settings(index=name, body={"index": {"refresh_interval": "1s"}})
    client.indices.refresh(index=name, request_timeout=3600)
    client.indices.forcemerge(index=name, max_num_segments=1, request_timeout=7200)
    if (count := client.count(index=name)["count"]) != len(chunks):
        raise SystemExit(f"{name} holds {count:,} chunks, expected {len(chunks):,}")
    print(f"{name}: {count:,} chunks, ACL {acl.version}")


def show(user: str, corpus: str = "subset") -> None:
    acl = load(corpus)
    chunks, _, _ = corpus_chunks(corpus)
    perms = Permissions(acl, {c.chunk_id: c.doc_id for c in chunks})
    principals = perms.principals(user)
    docs = perms.docs(principals)
    print(f"{user}: {len(principals)} principals, {len(docs):,} of {len(acl.docs):,} documents")
    for p in sorted(principals):
        print(f"  {p}: {len(perms.by_principal.get(p, ())):,} documents")


def main(argv: Sequence[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="per-user permissions at retrieval time")
    commands = cli.add_subparsers(dest="command", required=True)
    build_cli = commands.add_parser("build", help="derive an ACL per document")
    index_cli = commands.add_parser("index", help="build the BM25 side index with an acl field")
    who = commands.add_parser("show", help="a user's principals and documents")
    who.add_argument("user")
    for sub in (build_cli, index_cli, who):
        sub.add_argument("--corpus", default="subset", choices=CORPORA)
    args = cli.parse_args(argv)
    if args.command == "build":
        build(args.corpus)
    elif args.command == "index":
        index(args.corpus)
    else:
        show(args.user, args.corpus)


if __name__ == "__main__":
    main()
