# Permissions: who may read what, applied at retrieval time

**Status:** chosen and switched on (owner, 2026-12-27, D33): `enabled = true` under `[acl]` in `config.toml`. Filtered k-NN runs at ef_search 1600 and exactly below 20,000 permitted chunks (E48). It covers both corpora: the 50K subset the app serves (E48) and the full 512K-document corpus, 2.1M chunks (E49, section 4c).

**In short:**
- In a real company, search must never show someone a Slack thread, email or page they cannot open. In a RAG system that covers more than the result list: the reranker, the answering model, the quotes and the "open document" link all count.
- We filter **inside** both searches (BM25 and k-NN), **before** ranking, with one ACL per document that its chunks inherit. The reranker and the answering model only ever get permitted chunks. A second check after fusion fails closed.
- Measured for $0 on the dev questions (E36): **0 leaks** in 846 (question, user) pairs and 294 adversarial searches. Post-filtering instead (search everything, then drop what the user cannot read) left a one-group guest with **nothing at all in 60% of pairs**, and a typical colleague with 169 of 300 chunks.
- With no user, retrieval is unchanged: the same indices and the same request bodies, checked against E15's cached rankings (282 of 282 identical).
- The owner chose this design (D33, option B with E) and switched it on. E48 re-measured it with the filtered-search settings: recall@300 against exact search 0.972 (asker), 0.948 (colleague), 1.000 (guest), 0 leaks.

The benchmark ships no permissions, so the ACLs here are synthetic: derived from each document's channel, mailbox, project, space, repo or drive. The design and the measurements are real. The people and groups are approximations (section 6).

---

## 1. The problem in plain words

Ben in Sales asks "what did we promise Acme about data residency?". The best evidence might sit in a private #eng-security thread he is not in. If search finds it and the model reads it, then even an answer that leaves it out has used it. A citation, a quote or a "see also" link would show it to him directly.

So three things must hold for every question:
1. **Nothing forbidden is retrieved.** The reranker (Voyage) and the answering model (Anthropic) only get chunks the asker may read.
2. **Nothing permitted is lost.** Filtering must not quietly drop the documents the asker *can* see, or answers get worse for exactly the people with narrow access.
3. **It fails closed.** If the permission data or the index is missing or out of date, the system refuses to answer instead of answering from everything.

## 2. The options

| Option | How it works | Cost | Latency | Leak risk | Recall for narrow access | Complexity |
| --- | --- | --- | --- | --- | --- | --- |
| **A. Post-filter** | Search everything, drop forbidden chunks from the top k | none | none | low if the drop happens before the reranker, but every cache and log downstream sees forbidden ids | **poor**: k shrinks to whatever survives, often to 0 (E36) | low |
| **B. Pre-filter on an ACL field** (built) | An `acl` keyword field on every chunk; both queries carry `terms acl: <the user's principals>` | one field per chunk; a reindex of the affected chunks when a document's sharing changes | small: a terms filter on about 20 values, cached by the engine | low; stale until the reindex of a changed document | **full**: the engine returns k permitted chunks when they exist | medium |
| **C. Per-tenant or per-group indices** | One index per customer, team or group; search the indices the user can read | many indices and HNSW graphs; documents shared across groups are stored once per group | one query per index, then a merge; BM25 statistics differ by index, so scores are not comparable | lowest between tenants (hard isolation) | full | high |
| **D. Document-level security in the engine** | The search engine (OpenSearch Security, Elasticsearch DLS) adds the filter from the user's role | the security plugin, users and roles in the engine | similar to B | lowest: the app cannot forget the filter | full, if the engine's k-NN honours it (not verified here) | high |
| **E. Check again at answer and citation time** | Before showing an answer, check each cited and opened document against the source system's live permissions | an API call per shown document | +1 round trip | catches index staleness for what is shown | none by itself (it only removes) | low to medium |

A is what you get if permissions are an afterthought. C fits multi-tenant SaaS, where customers must never share an index. D is B moved into the engine. E is a complement, not an alternative: it catches the window between a sharing change and its reindex.

**Recommendation (for the owner to confirm, D33):** B, with E's check on what is shown. In this build that means the `acl` filter in both searches, a fail-closed check of every fused chunk, and the same check on the "open document" endpoint. A real deployment would add the live check against the source systems, and would move to D once the engine's k-NN filtering under DLS is verified.

## 3. What we built

**ACL derivation** (`python -m enterprise_qa.acl build`, cached in `data/cache/acl/acl.json` with a version hash). A document's ACL lists principals: `everyone`, `user:<id>` or `group:<name>`. A user's principals are their own id, their groups, and `everyone`. Groups are expanded at query time, so a change of membership needs no reindex.

| Source | Rule | Documents |
| --- | --- | ---: |
| Slack | public channel: everyone; private channel (12 listed: customer, people, security, finance, incidents): `group:slack/<channel>`, whoever posted in it | 16,472 public, 11,098 private |
| Gmail | the mailbox owner plus the sender and recipients inside the company | 11,742 |
| Jira, Linear | `group:<source>/<project>`, whoever appears in that project's tickets | 707 + 3,459 |
| Confluence | `internal`: everyone; `restricted`: `group:confluence/<space>`, the space's people | 608 + 105 |
| GitHub | everyone, except 4 private repos: `group:github/<repo>`, its contributors | 784 + 56 |
| Google Drive | own folder: owner and people named; shared drive: its members; the company drive: everyone | 589 + 1,793 + 98 |
| HubSpot | `group:hubspot/(root)`, everyone named on a CRM record (the CRM seats) | 1,479 |
| Fireflies | all-hands: everyone; other calls: the company's attendees | 28 + 982 |

The lists (which Slack channels are private, which repos, drives and call folders) live in `config.toml [acl]`. Group members are whoever appears in that container's documents. People are matched by name across spellings (`Ben Carter <ben.carter@redwood.ai>`, `ben_carter` and `Ben Carter (SRE)` are one user). Addresses outside the company domain are outsiders and get no access. Bots are dropped.

Coverage: 50,000 documents, 17,990 open to everyone (36%), 0 with an empty ACL; 22,129 users, 49 groups (median 159 members, largest 3,933). Every user can read the public 26.2% of chunks; the median user reads 27.7%, the broadest 66.1%.

**Enforcement** (`Retriever.search(question, user=...)`, the async twin, `Pipeline.ask(..., user=)`, the server's `Ask.user` and `/api/doc/{id}?user=`):
1. The user's principals are looked up. An unknown user is refused (`UnknownUser`), not given `everyone`.
2. BM25 runs on `chunks-blocks-400-extras-meta-acl`, the evaluated index's text plus `acl`, as `bool { must: <the same match query>, filter: terms acl }`. A filter does not change BM25 scores: unfiltered, the side index gives all 282 dev questions the same scores as the evaluated index.
3. k-NN uses OpenSearch's efficient filtering: the HNSW walk skips forbidden chunks, and when few chunks pass, the engine searches them exactly. In production the filter is the same `terms acl`. **Here it names the permitted chunk ids instead** (or the forbidden ones, whichever list is shorter), because a copy of the 1.26 GB vector index does not fit on Docker's 16 GB disk (2.4 GB free, flood stage at 95%), and the evaluated index must not be rewritten. It selects the same chunks; only the time to build the filter differs (section 4).
4. RRF fuses the two filtered lists. Every fused chunk is checked again against the ACL in Python. A forbidden one raises `PermissionLeak` and the request fails.
5. The reranker and the answering model see only the fused, permitted chunks. `/api/doc/{id}?user=` returns 404 for a forbidden document, so the response looks the same as for a missing one and does not confirm that the document exists.
6. The side index records the ACL version it was built from. A mismatch refuses every search with a user (`StaleIndex`).

**With no user, nothing changes.** `user=None` takes the old code path: the evaluated indices and the same request bodies (a unit test compares the bodies field by field). Before and after the change, the sync and async retrievers returned byte-identical rankings for all 282 dev questions, with the paid encoder and reranker replaced by deterministic stand-ins. The fused rankings also equal E15's cached ones, 282 of 282 (`acl_eval unchanged`).

## 4. Measured (E36, dev only, $0)

Three users per dev question, from broad to narrow access: the **asker** (someone allowed to read the first gold document), a **colleague** (any user), and a **guest** (one group and nothing else, like a contractor on one project). Both searches run at depth 300 two ways: **pre-filter** (the filter inside the query) and **post-filter** (the unfiltered top 300, forbidden chunks dropped). Exact k-NN in numpy over the permitted chunks is the ground truth for what the filtered HNSW walk misses.

**Recall and result counts** (846 pairs; recall is against exact search over the permitted chunks; gold recall is over the gold documents the user may read, by document rank in the fused list, before the reranker):

| user | pairs | permitted chunks (median) | k-NN recall@10, pre / post | k-NN recall@300, pre / post | post-filter: k-NN < 10 | fused < 100 (the reranker's input) | fused empty | gold recall@10, pre / post | gold recall@100, pre / post |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| asker | 282 | 30.9% | 0.990 / 0.982 | 0.864 / 0.467 | 1.4% | 12.4% | 0% | 0.921 / 0.908 (282 pairs) | 0.975 / 0.974 |
| colleague | 282 | 27.9% | 0.977 / 0.927 | 0.837 / 0.344 | 7.4% | 28.0% | 0% | 0.933 / 0.920 (139) | 0.961 / 0.961 |
| guest (one group) | 282 | 0.11% | 0.999 / 0.132 | 0.993 / 0.014 | 92.9% | 98.6% | **60.3%** | 1.000 / 1.000 (6) | 1.000 / 1.000 |

Pre-filtering always returned the full 300 chunks when the user had that many. Post-filtering kept on average 217 of 300 fused chunks for an asker, 169 for a colleague and 7 for a guest.

**Filtered HNSW against exact search, by ef_search** (`acl_eval ef`; times include the id-list filter, so they do not show the ef cost itself):

| search | pairs | recall@10 | recall@300 | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| unfiltered, ef 400 (the evaluated setting) | 282 | 0.992 | 0.954 | 19 | 81 |
| asker, ef 400 / 800 / 1600 / 3200 | 282 | 0.990 / 0.994 / 0.998 / 0.999 | 0.864 / 0.927 / 0.972 / 0.992 | 147-167 | 528-689 |
| colleague, ef 400 / 800 / 1600 / 3200 | 282 | 0.977 / 0.989 / 0.995 / 0.997 | 0.837 / 0.898 / 0.948 / 0.977 | 114-136 | 382-535 |

**Latency, each query timed alone** (`acl_eval latency`, the same 846 pairs, client wall time):

| query | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: |
| BM25, no filter (evaluated index) | 30 | 58 | 217 |
| BM25, `terms acl` filter (side index) | 29 | 55 | 103 |
| BM25, the same chunks as an id list | 125 | 248 | 834 |
| k-NN, no filter | 14 | 39 | 175 |
| k-NN, id-list filter (as built here) | 97 | 259 | 688 |
| building a user's scope (Python, uncached) | 7 | 12 | 21 |

**Attacks** (`acl_eval attacks`): the question is a private chunk's own text (up to 2,000 characters) and its own stored vector, asked by someone who may not read it, and by someone who may.

| case | runs | target found | unfiltered: target ranked 1st | chunks returned (mean) | leaks |
| --- | ---: | ---: | ---: | ---: | ---: |
| verbatim, outsider | 200 | 0 | 200 | 300 | 0 |
| verbatim, insider | 50 | 50 (all at rank 1) | 50 | 300 | 0 |
| one-user document, its owner | 4 | 4 (rank 1) | 4 | 300 | 0 |
| one-user document, 5 other users each | 20 | 0 | 20 | 300 | 0 |
| no principals at all | 20 | 0 | 20 | 0 | 0 |
| an unknown user | 1 | refused (`UnknownUser`) | - | - | - |

The 200 targets came from Gmail (99), private Slack (44), shared drives (18), Linear (15), Fireflies (12), HubSpot (6), Jira (3), personal drives (2) and a restricted Confluence space (1). Every returned chunk, in all 846 pairs and 294 attacks, was checked against the ACL file directly, not through the code under test: **0 leaks**.

**What the numbers say:**
- **Pre-filtering never runs dry; post-filtering does, exactly for the people with narrow access.** A guest on one project got no chunks at all in 60% of pairs after post-filtering, and fewer than 10 k-NN chunks in 93%, although they could read up to 300 matching chunks. Pre-filtering found the guest's own best matches with recall 0.993 at depth 300, because OpenSearch searches a small permitted set exactly.
- **For broad users, post-filtering hurts less than expected at the document level.** Gold recall@100 was the same (0.975 against 0.974, 0.961 against 0.961), because the gold document usually ranks high in both lists. But the reranker gets fewer candidates: under 100 in 12-28% of pairs, and the k-NN list keeps only 34-47% of the true top 300.
- **A filter costs HNSW recall at depth unless ef_search grows.** With 70% of chunks forbidden, the 400-candidate beam holds about 110 permitted ones, so filtered recall@300 fell from 0.954 (unfiltered) to 0.837-0.864. ef_search 1600 restores 0.948-0.972. Recall@10 barely moves (0.977-0.990). Applied in E48: filtered queries now use 1600, and scopes under 20,000 chunks are searched exactly, because ef 1600 alone stopped the exact fallback that had protected them (below).
- **The field filter is free; the id list is not.** On BM25, `terms acl` cost nothing measurable (29 against 30 ms P50). The same chunks as an id list cost +95 ms, about the overhead the k-NN id filter shows (14 → 97 ms). So with an `acl` field on the vector index, filtered k-NN should cost about what unfiltered k-NN does plus the exact-search cases. That is expected, not measured here.
- **The attacks show the filter, not luck, keeps text hidden.** Unfiltered, every attacking question ranked its private target first (200 of 200). Filtered, it never appeared, while the same question from an insider still found it first (50 of 50).

## 4b. Switched on (E48, dev only, $0)

| user | E36: ef 400 | ef 1600 alone | ef 1600 + exact below 20,000 |
| --- | ---: | ---: | ---: |
| asker | 0.864 | 0.972 | 0.972 |
| colleague | 0.837 | 0.948 | 0.948 |
| guest | 0.993 | 0.979 | 1.000 |

Filtered k-NN recall@300 against exact search, the same 846 pairs; 0 leaks in every run.

- **The wider beam helped broad users and hurt narrow ones.** OpenSearch's faiss filter searches exactly when the graph walk returns fewer than k hits. At ef 400 a guest with 1-4% of the chunks fell short of 300, so it got exact results by accident. At ef 1600 the walk found 300 approximate ones: `qst_0167`'s guest went from 1.0 to 0.55.
- **So the small case is explicit now.** `knn.advanced.filtered_exact_search_threshold = 20000` on the vector index (dynamic, per segment; this index has one segment) sends every scope under 20,000 permitted chunks to exact search. Guest scopes reach 9,963 chunks at most and broad ones start at 54,740, so the value sits in the gap. `acl index` sets it; the Retriever refuses to load permissions if the index disagrees with `[acl] exact_below`.
- **Not every broad pair gained.** 28 of 282 colleague pairs lost recall: a 400-wide walk that fell short had been searched exactly, and the 1600-wide one does not fall short (`qst_0427`, 1.0 → 0.32). 251 gained.
- **Time:** filtered k-NN 79 ms at P50 with the id list, unfiltered 10 ms, the same gap as in E36. ef 1600 added nothing visible.

## 4c. The full corpus (E49, dev only, $0)

The same design over 2,131,547 chunks. The ACL covers 511,958 documents: 184,056 public, 97,403 users, 50 groups. BM25 filters a side index by `terms acl`, as on the subset. k-NN filters by `terms acl` on the vector index itself: an id list of 650K chunks would be too large, so every chunk carries its document's ACL. The vector index was deleted and rebuilt, since a copy did not fit on disk. Its forcemerge ran out of disk, so it has 35 segments.

| user (282 each) | permitted chunks (median) | k-NN recall@300 vs exact | pairs under 0.8 | post-filtering: nothing found |
| --- | ---: | ---: | ---: | ---: |
| asker | 650,752 | 0.989 | 2 | 0% |
| colleague | 571,894 | 0.978 | 5 | 0.7% |
| guest | 2,102 | 0.999 | 0 | 67% |

- **0 leaks** in 846 pairs and 390 attacks. An outsider never found the target document (0 of 300), which unfiltered search ranks first 296 times.
- **Latency:** filtered k-NN 330 ms at P50 and 3.4 s at P99, against 59 ms unfiltered. The BM25 filter costs about 40 ms. The P99 cause was not measured.
- **Better recall than the subset,** likely because `exact_below` is applied per segment and the index has 35 of them: small segments are searched exactly. This is an estimate.
- **The rebuild changed k-NN with no user too.** An HNSW build is random. The new graph is closer to exact search (recall@300 0.980 against 0.892 before). BM25 is unchanged.

## 5. Edge cases seen

- `qst_0003`, guest of `group:slack/postmortems` (0.15% of chunks): post-filter returned 0 BM25, 0 k-NN and 0 fused chunks; pre-filter returned 300 permitted ones.
- `qst_0006`, guest of `group:google_drive/finance-and-legal` (0.11%): post-filter 0; pre-filter 237, which is every permitted chunk the searches could match, equal to exact search.
- `qst_0264`, colleague `tommy---network-ops` (26% of chunks): the hardest broad case. Filtered HNSW at ef 400 kept 0.5 of the exact top 10 and 0.28 of the top 300. Post-filter left 8 BM25 and 6 k-NN chunks. The odd id comes from a name written as "Tommy - Network Ops": the name matching keeps role suffixes it cannot recognise.
- `qst_0271`, asker `amara-diallo` (41%): filtered HNSW recall@300 0.26 at ef 400, recall@10 0.9. The gold document was still first in both fused lists.
- `qst_0439`, asker `john-nvidia`: the one pair where post-filtering lost a gold document from the fused top 100 (gold recall@100 0.75 against 1.0). The post-filtered fused list had 122 chunks.

## 6. What is not handled

- **ACL changes and staleness.** Our ACL is a snapshot. A real system takes permission events from each source (a channel member removed, a Drive file unshared) and updates `acl` on that document's chunks. Until then the index is stale. Group membership is expanded at query time, so removing someone from a group takes effect at once. A change to a *document's* sharing does not. The version check only catches a whole index built from a different ACL file, not one document out of date; the live check of option E is what covers that window.
- **Identity and group expansion.** People are matched by name. Two people who are both written "Maya (CS)" become one user. Real systems map each source's account to one identity (SSO, SCIM) and expand nested and dynamic groups ("all of engineering"), which can reach thousands of principals. A filter that large needs group ids in the ACL, never the users they expand to.
- **Who the user is.** The `user` field in the request is a stand-in for the login session. A real server takes it from the authenticated session, never from the request body, or anyone could claim to be the CEO.
- **Caching across users.** No answer or retrieval cache exists today. Any future one must be keyed by the user's principal set (with the ACL version), never by the question alone, or one user's answer reaches another. The query embedding can be shared, because it depends only on the question. The browser keeps conversation history per browser, so a shared machine shares it.
- **The model providers see the data.** Permitted chunks still go to Voyage (rerank) and Anthropic (answers). That needs the providers' data-processing terms and zero retention, or self-hosted models for the most sensitive sources. Filtering decides *which* text leaves, not *whether* text leaves.
- **Side channels.** Answer length, "I don't know" against an answer, the number of sources and timing can all hint that something exists. With no permitted chunks, the app still calls the answering model with an empty context. It should answer "I don't know" without that call.
- **Audit.** Nobody logs which user saw which documents. A real system must, for security reviews.
- **Outsiders without an email address.** Customers on a call transcript who appear only by name are counted as users. Only email addresses are recognised as outside the company.
- **Production k-NN filter cost.** The `terms acl` filter on the vector index was not measured on the 209K chunks (disk). The BM25 side index shows the field filter costs nothing measurable; the throwaway-index test runs it on k-NN.
- **Filtered k-NN latency on the full corpus.** 3.4 s at P99 (E49), not yet explained. The app serves the subset.

## 7. Interview questions

**1. Why filter before ranking and not after?**
After is simple, but k stops meaning anything: you asked for 300, and the user may be allowed only 30 of them, or none. In E36, post-filtering left a one-group guest with no chunks at all in 60% of pairs, while pre-filtering found the guest's best matches with recall 0.993 against exact search. Filtering after the reranker would be worse still: forbidden text would already have gone to Voyage.

**2. How does HNSW cope with a restrictive filter?**
Badly, if it just walks the graph: most neighbours are filtered out, and the walk can run out of permitted nodes and stall. OpenSearch's efficient filtering checks how many documents pass the filter. If few do, it scores them exactly, without the graph. Otherwise it walks the graph and skips the forbidden ones. In E36 the narrow guest scopes (a median of 0.11% of chunks) were searched exactly, with recall 0.993. The broad scopes are where the graph walk loses ground: about 70% of chunks were forbidden, so ef_search 400 held only about 110 permitted candidates. Recall@300 against exact search fell from 0.954 (unfiltered) to 0.837. Raising ef_search to 1600 for filtered queries brings it back to 0.948. Recall@10 hardly moved (0.977).

**3. Someone is removed from #eng-security. What happens?**
Their next search no longer carries `group:slack/eng-security`, because group membership is resolved at query time, so no reindex is needed. If instead one thread is moved to another channel, its chunks' `acl` must be rewritten: a partial update by doc id, seconds to minutes behind. That window is why the shown citations should be checked again against the source of truth before display.

**4. How do you prove there are no leaks?**
With an oracle that does not share code with the filter: the test reads the ACL file directly, while the filter uses OpenSearch queries and prebuilt indexes. Then attack it. The strongest attack is a question that *is* a private chunk, its own text and its own vector, asked by an outsider. Unfiltered, that chunk ranks first in 200 of 200 attacks. Filtered, it never appears, nor does any other forbidden chunk (294 attacks, 846 ordinary pairs, 0 leaks). Plus edge cases: an unknown user is refused, an empty principal set returns nothing, a one-person document is found by its owner and by no one else.

**5. Where would this break at scale?**
In three places. First, principal lists: a user in 2,000 groups makes a large terms filter, so keep groups coarse or precompute "access sets". Second, ACL churn: a busy Drive reshares constantly, and every change is a reindex. Third, caches: anything cached must be keyed by the principal set. For hard isolation between customers, use per-tenant indices (option C), with this filter inside each tenant.
