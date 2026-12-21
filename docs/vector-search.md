# Vector search: exact vs approximate, HNSW, and its alternatives

A teaching note for Gate D (vector store). It uses our own numbers as examples.
Facts about parameters, defaults and limits were checked against the sources at the end
(checked 2026-12-21). Where a fact could not be checked, the text says so.

Two kinds of "recall" appear below. Do not mix them up:

| Name | Compares | Example |
|---|---|---|
| **Retrieval recall@10** | our top 10 vs the *labelled* gold documents | fused BM25 + vector = 0.865 on 282 dev questions |
| **ANN recall@k** | the approximate index's top k vs the *exact* (numpy) top k | "HNSW found 296 of the 300 chunks numpy found" = 0.987 |

On average an ANN index loses retrieval recall. On one question it can gain by luck: if it misses
a non-gold chunk that exact search ranked high, a gold chunk moves up. Exact search is the reference.

---

## 1. Why approximate search at all

**What we do today.** Every chunk is a 1024-number vector of length 1. A question becomes
one more vector. We multiply the question vector by the whole matrix of 207,927 chunk
vectors, which gives 207,927 scores, and keep the top 300. That is exact ("flat", "brute
force") search. P50 is 5 ms on an M4 Pro laptop.

**The cost grows in a straight line with the number of vectors.** Each query touches every
vector once.

| Corpus | Vectors | Multiply-adds per query | float32 matrix in RAM | Rough latency per query* |
|---|---|---|---|---|
| 50K-doc subset (today) | 207,927 | 213 million | 0.85 GB | 5 ms (measured) |
| Full corpus | ~2.1 M | 2.15 billion | 8.6 GB | ~50 ms (10x) |
| A large company | 100 M | 102 billion | 410 GB | ~2.5 s, and does not fit in RAM |

\* Scaled linearly from our 5 ms. The scan is limited mainly by how fast memory can be read
(0.85 GB in 5 ms is about 170 GB/s). This is an estimate, not a measurement.

**When exact is fine.** At 208K vectors, 5 ms is already fast. One user, one laptop, no
filters: exact search is the simplest correct answer. It also gives perfect ANN recall.

**When exact stops being fine.**

1. **CPU per query x queries per second.** One 2.1M-vector scan reads 8.6 GB. If one scan
   takes ~50 ms and uses most of the memory bandwidth, the machine serves about 20 queries
   per second in total. HNSW looks at a few thousand vectors per query, not 2.1 million.
2. **Memory on a cheap host.** 8.6 GB of float32 must sit in RAM. A small cloud VM with
   4-8 GB cannot hold it. Compression (Section 5) helps both exact and approximate search.
3. **Filters.** "Only Jira tickets from 2024" means scanning everything and throwing most
   away, or keeping a separate matrix per filter value. A database index handles this better.
4. **Updates.** A numpy matrix has to be rebuilt or appended to by hand. A vector store
   handles inserts and deletes.

**Trade-off in one line.** Approximate nearest neighbour (ANN) search gives up a little ANN
recall (say 0.95-0.99) to make query cost grow roughly with log N instead of N.

---

## 2. HNSW in detail

HNSW = **Hierarchical Navigable Small World** graph (Malkov & Yashunin, arXiv 1603.09320).

### 2.1 The idea: a graph you can walk

Make every chunk a node. Link each node to a few chunks that are close to it in vector space.
To search, start somewhere and keep walking to whichever neighbour is closer to the question.
Stop when no neighbour is closer. This is a **greedy walk**.

A plain graph has one problem: with only short links, the walk takes many small steps across
200K nodes. A "small world" graph also has some long links, like a few highways between
cities, so any node is a few hops from any other.

### 2.2 The hierarchy: a skip list for vectors

HNSW puts the long links and short links on different **layers**:

- **Layer 0** holds every node, linked to its close neighbours (short links).
- **Layer 1** holds a random small fraction of nodes, linked to each other. Because there are
  fewer nodes, their "nearest" neighbours are further away: these are the highways.
- **Layer 2, 3, ...** hold even fewer nodes.

This is the same trick as a skip list: express lanes on top, local streets at the bottom.
Search zooms in: big jumps on top layers, small steps on layer 0.

### 2.3 Which layer does a chunk reach?

When a chunk is inserted, it draws a random top layer:

```
level = floor( -ln( uniform(0,1) ) * mL ),    mL = 1 / ln(M)
```

With M = 16, mL = 1/ln(16) = 0.36. The chance to reach layer 1 or higher is about 1/M = 1/16,
layer 2 or higher about 1/256, and so on (exponential decay). The paper says 1/ln(M) "corresponds
to the skip list parameter p=1/M". For our 207,927 chunks with M = 16, expect about:

| Layer | Nodes (expected) |
|---|---|
| 0 | 207,927 (all) |
| 1 | ~13,000 |
| 2 | ~810 |
| 3 | ~50 |
| 4 | ~3 |

So the graph is only 4-5 layers tall. That is where "log N" comes from.

### 2.4 Searching

1. Start at the **entry point**: a node on the top layer.
2. On each upper layer, walk greedily with a candidate list of size 1 (the paper uses ef = 1
   here). When no neighbour is closer, drop to the next layer from that node.
3. On **layer 0**, search with a candidate list of size **ef** (`ef_search`). Keep the ef best
   nodes seen so far. Repeatedly take the closest unexplored candidate, look at its neighbours,
   and add any that beat the worst of the ef. Stop when the closest unexplored candidate is
   worse than the worst kept result.
4. Return the best k from those ef. So k must be ≤ ef.

A bigger ef means a wider search on layer 0: more distance computations, higher ANN recall.

### 2.5 Inserting (building the graph)

For each new chunk:

1. Draw its top layer (Section 2.3).
2. Search down from the entry point as in Section 2.4, but on every layer the chunk belongs to,
   use a candidate list of size **ef_construction**.
3. From those candidates pick **M** neighbours using the **neighbour-selection heuristic**:
   take candidates from nearest to furthest, and keep one only if it is closer to the new chunk
   than to any neighbour already kept. This spreads links in different directions instead of
   linking to five near-copies of the same Slack thread. The paper shows this matters most for
   clustered data, where plain "closest M" makes search get stuck at cluster edges.
4. Link both ways. If a neighbour now has too many links (more than M on upper layers, more
   than M_max0 = 2M on layer 0), prune its list with the same heuristic.

### 2.6 Why it is approximate

The walk is greedy. It can stop at a **local minimum**: a node with no closer neighbour,
while the true nearest chunk sits in another part of the graph with no link in between.
A bigger ef keeps more paths open, so it escapes most local minima, but nothing guarantees
the exact top k. Pruning and deletes can also leave parts of the graph poorly connected.

### 2.7 A worked walk-through (made-up 2D points)

Real vectors have 1024 dimensions. Here we use 2D so we can draw it. Each point is a chunk.

| Id | Chunk | (x, y) |
|---|---|---|
| A | eng-runtime Slack thread: "p99 spiked on textgen in us-west-2" | (2, 8) |
| B | INC-9821 postmortem: "brief p99 latency jump, cause: cold KV cache after deploy" | (3, 7) |
| H | #inference-oncall alert email | (3.5, 7.5) |
| G | Jira: GPU node pool upgrade | (5, 4) |
| C | Jira INFRA-412: autoscaler tuning | (6, 6) |
| D | Confluence: us-west-2 runbook | (8, 2) |
| E | Sales call: renewal pricing | (1, 1) |
| F | Email: quarterly OKRs | (9, 9) |

```
Layer 2:   F                                   (entry point)
           |
Layer 1:   F ---- C ---- E                     (highways)
           |      |      |
Layer 0:   A - H - B - C - G - D - E - F ...   (every chunk, short links;
                                                 drawn as a line, really a graph)
```

Question q = "What caused the brief p99 latency jump on the hosted text generation endpoint
in us-west-2?", embedded at (3, 7.5).

1. **Layer 2.** Only F. Distance(q, F) = 6.2. Go down from F.
2. **Layer 1.** F's neighbours: C = 3.4, E = 6.8. C is closer, move to C. C's neighbours
   (F, E) are not closer. Local minimum on this layer. Go down from C.
3. **Layer 0, ef = 3.** C's neighbours: B = 0.5, G = 4.0, D = 7.4. Keep {B, C, G}. Expand B:
   its neighbours A = 1.1, H = 0.5. Keep {B, H, A}. Expand H and A: nothing new beats A.
   Stop.
4. **Answer (k = 3):** B (INC-9821 postmortem), H (oncall alert), A (Slack thread). In this toy
   we touched all 8 points; on 208K chunks the same walk touches a few thousand, not
   207,927.

**How it fails.** Suppose layer 0 had no link from C to B and ef = 1. From C the walk would
see G (4.0), which is worse than C (3.4), and stop at C: the right chunks are never seen.
With ef = 3, G stays in the list as a "maybe", its neighbours get checked, and if G links to H or B
the walk still reaches the right chunks. That is the job of ef.

---

## 3. Every HNSW parameter and what it trades

### 3.1 The knobs

**M (max links per node per layer).** More links = more routes = higher recall, especially
for high-dimensional data. Costs memory (graph size grows with M) and build time. Layer 0
allows **M_max0 = 2M** links; the paper found 2M close to optimal and M on layer 0 "a very
strong performance penalty at high recall". The paper suggests M between 5 and 48.

**ef_construction (candidate list while building).** Bigger = better neighbours chosen =
better graph = higher recall at the same ef_search. Costs build time only, not query time or
memory. The paper: make it large enough that recall during construction is close to 1 (0.95 is
enough), and going higher gives "little extra performance" for much longer builds.

**ef_search (candidate list while searching).** The main query-time knob. Bigger = more
nodes visited = higher ANN recall and higher latency. No rebuild needed. Must be ≥ k.

**Space type (distance).**

| Name | Formula (u, v vectors) | Best = |
|---|---|---|
| L2 (Euclidean) | sum((u - v)²) | smallest |
| Inner product | u · v | largest |
| Cosine | (u · v) / (|u| |v|) | largest |

Voyage says its embeddings "are normalized to length 1". When |u| = |v| = 1, cosine = u · v,
and L2² = 2 - 2(u · v). All three give the **same ranking**. So pick inner product (cheapest,
no division) or cosine (safe if a vector is ever not normalised). Only the score scale differs,
which matters if you threshold or normalise scores later.

### 3.2 Memory

The faiss wiki gives, for HNSW with float vectors: **(d × 4 + M × 2 × 4) bytes per vector**.
That is d float32 numbers plus 2M four-byte neighbour ids on layer 0 (upper layers add little).
OpenSearch adds 10% overhead and writes it as:

```
HNSW fp32:  1.1 × (4 × d + 8 × M)  bytes per vector
HNSW fp16:  1.1 × (2 × d + 8 × M)
HNSW int8:  1.1 × (1 × d + 8 × M)          (byte vectors)
HNSW 1-bit: 1.1 × (d / 8 + 8 × M)          (binary vectors)
```

Worked for d = 1024, M = 16 (multiply by 1 + replicas for an OpenSearch cluster):

| Precision | Bytes per vector | 207,927 chunks | 2.1 M chunks |
|---|---|---|---|
| fp32 | 4,646 | 0.97 GB | 9.8 GB |
| fp16 | 2,394 | 0.50 GB | 5.0 GB |
| int8 | 1,267 | 0.26 GB | 2.7 GB |
| 1-bit | 282 | 0.06 GB | 0.59 GB |

**Lesson for our data:** at 1024 dimensions the vectors are 97% of the bytes and the graph is
3% (128 of 4,224 raw bytes). Raising M from 16 to 32 only moves 2.1M fp32 from 9.8 GB to
10.1 GB. Precision (fp32 → fp16 → int8) is the knob that changes memory.

pgvector stores data in Postgres pages, not in this layout. Its README says a `vector` takes
`4 × dimensions + 8` bytes and a `halfvec` `2 × dimensions + 8` bytes. pgvector does not
publish an HNSW memory formula; we will measure index size in the experiment.

### 3.3 Build time

Each insert is a search with ef_construction, so build time grows with N × ef_construction
(times a log factor), and with M. The paper built a 10M-vector SIFT index with
ef_construction = 100 in 3 minutes on a 40-thread server. Builds parallelise well.
pgvector: builds are "significantly faster" when the graph fits in `maintenance_work_mem`,
and use 2 parallel maintenance workers by default.

### 3.4 Deletes and updates

HNSW graphs do not like deletes. Removing a node can cut the paths that ran through it.

- **faiss**: "HNSW ... does not support removing vectors from the index."
- **OpenSearch**: a delete marks the document as deleted; searches skip it, and the graph
  is rebuilt when Lucene merges segments. (This is standard Lucene behaviour. I did not find
  a sentence in the OpenSearch k-NN docs that states it, so treat it as unverified.)
- **pgvector**: deletes leave dead rows; VACUUM repairs the index. "Vacuuming can take a
  while for HNSW indexes. Speed it up by reindexing first."
- An update is a delete plus an insert.

Many deletes over time = "tombstones" that waste memory and a graph that slowly gets worse.
The fix is a periodic rebuild or merge. Our corpus is static, so this matters less for us.

### 3.5 Typical values and defaults

| Library | M | ef_construction | ef_search |
|---|---|---|---|
| Paper | 5-48 suggested | "large enough" for ~0.95 build recall | ≥ k |
| OpenSearch faiss | 16 | 100 (256 at 8x/16x/32x compression) | 100 (256 at 8x/16x/32x) |
| OpenSearch lucene | 16 | 100 | not an index setting; max(k, ef_search) is passed |
| pgvector | 16 | 64 | 40 (`hnsw.ef_search`) |
| Qdrant | 16 | 100 (`ef_construct`) | defaults to ef_construct |

Common ranges in practice: M 16-64, ef_construction 100-512, ef_search 40-512.

### 3.6 Turn this knob up →

| Knob ↑ | ANN recall | Query latency | Memory | Build time | Rebuild needed? |
|---|---|---|---|---|---|
| M | ↑ (more for high d, high recall) | ↑ a little (more neighbours per hop) | ↑ (8 bytes × M per vector) | ↑ | yes |
| ef_construction | ↑ (better graph) | — | — | ↑↑ | yes |
| ef_search | ↑ (until it plateaus) | ↑ roughly linearly | — | — | no, per query |
| Precision (fp16 → fp32) | ↑ a little | ↑ (more bytes read) | ↑↑ (2x) | ↑ | yes |

---

## 4. Other retrieval-time parameters in our pipeline

**k / depth (we keep 300).** We ask each retriever for its top 300 chunks before fusion. For
HNSW, ef_search must be ≥ 300, so the candidate list is much larger than the defaults (40 or
100). In pgvector before 1.0, results were "limited by the size of the dynamic candidate list
(`hnsw.ef_search`)", and the README recommended ef_search "at least twice the LIMIT". In
OpenSearch faiss, `k` is the maximum returned "for each segment of a shard", and each shard
returns up to `size` hits. Deep k is the main reason our experiment must sweep ef_search.

**Oversampling and rescoring.** With compressed vectors (int8, 1-bit, PQ), first search the
small vectors for, say, 2 × k candidates, then re-score those candidates with full float32
vectors and keep the best k. This recovers most lost recall for little cost. OpenSearch:
`rescore.oversample_factor` in [1.0, 100.0]; on by default at compression 4x and above; when
turned on, the default factor is 3.0 below 768 dims, 2.0 for 768-999 and **1.0 for ≥ 1000
dims** (so for our 1024-d vectors, set it explicitly). pgvector's README shows the same idea:
search binary vectors by Hamming distance, then re-rank by cosine. Qdrant calls it
`oversampling` + `rescore`. LanceDB calls it `refine_factor`.

**Filters.** Example: "only Jira tickets" = maybe 10% of chunks.

| Strategy | How | Risk |
|---|---|---|
| Post-filter | ANN top k, then drop non-matching | a restrictive filter can leave far fewer than k results |
| Pre-filter + exact | filter rows first, then brute-force the survivors | exact but slow when the survivors are many |
| Filtered traversal | apply the filter while walking the graph | best of both; needs engine support |

Why post-filtering starves: pgvector's older README example: "If a condition matches 10% of
rows, with HNSW and the default `hnsw.ef_search` of 40, only 4 rows will match on average."

- **pgvector** has iterative index scans (added in 0.8.0): keep scanning more of the index
  until enough rows pass the filter, up to `hnsw.max_scan_tuples` (20,000 by default) or
  `ivfflat.max_probes`. Modes: `strict_order` and `relaxed_order`. **pgvector 1.0 enables
  them by default for HNSW** (the README does not say which mode is the default: unverified).
  A B-tree index on the filter column, partial indexes or partitioning are the other tools.
- **OpenSearch** "efficient k-NN filtering" applies the filter during the search, for Lucene
  HNSW and faiss HNSW/IVF. A `post_filter` and a scoring-script exact pre-filter also exist;
  the docs recommend the exact scoring script only for very restrictive filters.
- **Qdrant** adds extra graph links per indexed payload value ("filterable HNSW"), switches to
  exact search when a filter matches few points (`full_scan_threshold`), and from v1.16 can
  use ACORN (check neighbours of neighbours when direct neighbours are filtered out).

**Hybrid fusion.**
- **RRF** (what we use): score = Σ 1 / (k + rank), k = 60. Uses ranks only, so BM25 scores
  (0-30ish) and cosine scores (0-1) never need to be put on one scale. OpenSearch's
  `score-ranker-processor` does RRF with `rank_constant` default 60 (since 2.19).
- **Weighted score normalisation**: rescale each list's scores (OpenSearch: `min_max`
  default, `l2`, `z_score`), then take a weighted mean. Needs weights to be tuned on dev.
  Depends on score scale, which is where the choice of inner product vs cosine shows up.

**Segments and shards (OpenSearch).** Faiss builds "a native library index ... for each
`knn_vector` field and Lucene segment pair". So 20 segments = 20 graph searches per query,
each returning up to k, then merged. The docs say to "keep the number of segments under
control" and recommend one segment per shard for latency. Force-merge after the bulk load
(our corpus is static, so this is cheap) and raise the refresh interval while indexing.
Also run the warmup API (`GET /_plugins/_knn/warmup/<index>`), because the first queries load
the graphs into memory and "complete in a few seconds".

---

## 5. Alternatives to HNSW

**Flat / brute force.** What we do now. Exact. No index, no training, no parameters.

**IVF (inverted file), IVF-Flat.** Run k-means to get `nlist` centroids ("lists"). Each
vector goes in the list of its nearest centroid. At query time, find the `nprobe` closest
centroids and scan only those lists. Needs a training step on sample data. faiss suggests
nlist between 4√N and 16√N and 30 × nlist to 256 × nlist training vectors. pgvector
suggests `lists = rows / 1000` up to 1M rows and `sqrt(rows)` above that, with
`probes = sqrt(lists)` (the default since 1.0). For 207,927 rows: lists ≈ 208, probes ≈ 14.
OpenSearch faiss defaults are `nlist = 4` and `nprobes = 1`, which are far too low for us.

**Product quantization (PQ, IVF-PQ).** Cut each 1024-d vector into `m` sub-vectors (say 64
pieces of 16 numbers). For each piece, learn 2^nbits (256 for nbits = 8) prototype pieces
and store only the prototype id. A vector becomes m × nbits / 8 bytes: 64 bytes instead of
4,096 (64x smaller). Distances become approximate, so recall drops; rescore with full vectors.
Needs training. OpenSearch faiss `pq`: `m` must divide the dimension; `code_size` (nbits) ≤ 8,
and must be 8 with HNSW.

**Scalar quantization (fp16, int8).** Store each number in fewer bits. fp16 halves memory with
"minimal loss in recall" (OpenSearch). int8 is 4x smaller; Qdrant reports the error is "usually
less than 1%". No training for fp16; int8 needs a value range.

**Binary quantization.** Keep only the sign of each number: 1 bit, 32x smaller. Compare by
Hamming distance (very fast). Recall alone is poor; with oversampling + rescoring it can be
high (Qdrant reports 0.9966 on 3072-d vectors with 3x oversampling). Works better for higher
dimensions.

**DiskANN / Vamana.** A graph index (Vamana) designed for SSD. Compressed vectors live in RAM;
the graph and full vectors live on SSD. The NeurIPS 2019 paper serves a billion points on one
machine with 64 GB RAM at over 95% 1-recall@1 and under 3 ms mean latency. Available as
pgvectorscale's StreamingDiskANN (not verified here) and OpenSearch's JVector plugin
(`disk_ann`, verified).

**ScaNN (Google).** Partitioning plus "anisotropic" quantization: when compressing, it
penalises error that would change the *ranking* of high-scoring items more than other error
(ICML 2020). Strong speed/recall on inner-product search. Not offered by the stores we consider.

**Matryoshka dimension truncation.** Some models put the most important information in the
first dimensions, so you can keep the first 512 of 1024 numbers. Voyage docs: voyage-4-lite
supports `output_dimension` 2048, 1024 (default), 512, 256, and `output_dtype` float, int8,
uint8, binary, ubinary. Their truncation example re-normalises the shorter vector to length 1;
we must do the same, or dot product stops equalling cosine. Halving dimensions halves memory
and scan time, and stacks with fp16 or int8.

### Trade-offs table (per 1 million 1024-d vectors)

Memory is raw data plus index overhead, before the OpenSearch 1.1 factor. "Rescoring" means
the full vectors are still kept somewhere (often on disk).

| Method | One line | RAM per 1M | ANN recall | Latency | Build | Updates | Available in |
|---|---|---|---|---|---|---|---|
| Flat | scan every vector | 4.1 GB | 1.0 | grows with N | none | trivial | all (OpenSearch exact / script score, pgvector without index, Qdrant exact, LanceDB default without index) |
| HNSW fp32 | layered graph walk | 4.2 GB (M = 16) | 0.95-0.99+, tunable | lowest | slow, CPU heavy | inserts fine, deletes degrade | OpenSearch faiss/lucene, pgvector, Qdrant, LanceDB (IVF_HNSW_*) |
| IVF-Flat | k-means lists, scan nprobe lists | 4.1 GB + centroids | 0.9-0.99, tunable by nprobe | low-medium | fast, needs training | inserts fine; lists drift if data shifts | OpenSearch faiss `ivf`, pgvector `ivfflat`, LanceDB |
| IVF-PQ | IVF + 64-byte codes | ~0.07 GB (m = 64) | lower; needs rescoring | low | training, medium | as IVF | OpenSearch faiss `pq`, LanceDB `IVF_PQ`, Qdrant PQ (no IVF) |
| SQ fp16 | 16-bit floats | 2.0 GB (+ graph) | ≈ fp32 | ≈ fp32 or faster | as base index | as base index | OpenSearch faiss `sq` / `half_float` (3.9+), pgvector `halfvec` |
| SQ int8 | 8-bit ints | 1.0 GB (+ graph) | slightly lower (~1% error) | faster | as base index | as base index | OpenSearch byte vectors / Lucene SQ, Qdrant scalar, LanceDB `IVF_HNSW_SQ` |
| Binary + rescore | 1 bit per dim | 0.13 GB (+ graph) | low alone, high with rescore | fast | fast | as base index | OpenSearch binary / 32x, pgvector `bit` + `binary_quantize`, Qdrant binary, LanceDB `IVF_RQ` (RaBitQ) |
| DiskANN / Vamana | SSD graph, compressed in RAM | ~0.03-0.13 GB in RAM | high (95%+ at 1B scale) | low, needs fast SSD | slow | Fresh-DiskANN handles updates | OpenSearch JVector plugin, pgvectorscale (unverified) |
| ScaNN | partitions + anisotropic quantization | config dependent | high for inner product | very low | training | weak | ScaNN library, Google products; none of ours |
| Matryoshka 512 | keep first 512 dims | 2.0 GB fp32 | small retrieval-quality drop (measure it) | half of 1024-d | re-embed or slice | — | any store; it is a property of the vectors |

The recall and latency columns are qualitative. Our Gate D experiment gives the real numbers
for our data.

---

## 6. Which store supports what

**OpenSearch k-NN (we run 3.10.1).**
- Engines: `faiss` (HNSW, IVF; the general pick for large scale), `lucene` (HNSW; smaller
  deployments, "smart filtering"), `nmslib` (deprecated), `jvector` (plugin, DiskANN-style).
- Space types: faiss HNSW `l2`, `innerproduct`, `hamming`, `cosinesimil` (2.19+). Lucene HNSW
  `l2`, `cosinesimil`, `innerproduct` (2.13+).
- Compression: faiss `sq` encoder with `bits` 1, 2, 4 or 16 (16-bit type `fp16` default, or
  `bf16`); `pq`; byte and binary vector types; `half_float` data type (3.9+);
  `compression_level` 2x-32x; disk-based search (2.17+) at 4x and above keeps quantized vectors
  in memory and full vectors on disk for rescoring. `mode: on_disk` is deprecated as of 3.9.
- Query-time `method_parameters`: `ef_search` (faiss and lucene), `nprobes` (faiss IVF).
- Maximum `knn_vector` dimension: not verified here (1024 is well within common limits).

**pgvector (latest 1.0.0, 2026-12-08; Postgres 15+).**
- Index types: `hnsw` (m = 16, ef_construction = 64, `hnsw.ef_search` = 40) and `ivfflat`
  (`lists`, `ivfflat.probes` default sqrt(lists) since 1.0).
- Types and index limits: `vector` up to 2,000 dims indexed (16,000 stored); `halfvec` up to
  4,000 indexed; `bit` up to 64,000; `sparsevec` up to 1,000 non-zero elements (HNSW only).
  Our 1024-d vectors fit as `vector` or `halfvec`.
- Operators: `<->` L2, `<#>` negative inner product, `<=>` cosine distance, `<+>` L1,
  `<~>` Hamming, `<%>` Jaccard.
- Half precision via an expression index (`embedding::halfvec(1024)`); binary quantization
  via `binary_quantize(embedding)::bit(1024)` with re-ranking.
- Iterative index scans (0.8.0+), on by default for HNSW in 1.0.
- Big plus: SQL filters, joins and transactions in the same database as the metadata.

**Qdrant.** HNSW only (m = 16, ef_construct = 100), filterable HNSW with payload indexes,
ACORN (1.16+), quantization: scalar int8, binary (1, 1.5, 2 bits), product, and TurboQuant
(4-32x), with oversampling + rescoring.

**LanceDB.** Embedded, files on disk. Brute force when there is no index ("fast even without
an index"; index suggested around 1M rows). Index types `IVF_PQ`, `IVF_HNSW_SQ`,
`IVF_HNSW_FLAT`, `IVF_RQ` (RaBitQ). Search knobs `nprobes`, `ef`, `refine_factor`.

---

## 7. Our measurements

From EVALS E11: the 207,927 voyage-4-lite vectors of the 50K subset, 282 dev questions, top 100,
M=16, ef_construction=128, both stores in Docker on an M4 Pro laptop, timed from the client.

| Config | Overlap@10 with exact | Fused recall@10 | P50 ms | P95 ms | Graph in memory |
|---|---|---|---|---|---|
| exact (numpy) | 1.000 | 0.859 | 5.4 | 6.5 | 850 MB matrix |
| OpenSearch faiss fp16, ef 100 | 0.962 | 0.853 | 5.5 | 8.0 | 436 MB |
| OpenSearch faiss fp16, ef 200 | 0.985 | 0.847 | 6.5 | 8.9 | 436 MB |
| OpenSearch faiss fp16, ef 400 | 0.995 | 0.857 | 7.6 | 9.7 | 436 MB |
| pgvector halfvec, ef 200 | 0.987 | 0.851 | 6.3 | 9.0 | 541 MB |
| pgvector halfvec, ef 400 | 0.995 | 0.858 | 7.6 | 10.9 | 541 MB |

What the numbers taught us:
- **ef_search is the knob that matters.** 100 → 400 moved overlap@10 from 0.96 to 0.995 for about 2 ms.
- **fp16 cost nothing measurable** against fp32 (same overlap at every ef) and halved the graph
  (842 → 436 MB in OpenSearch). At 2.1M chunks that is roughly 4.4 GB instead of 8.6 GB.
- **HNSW misses are not always near-ties.** For `qst_0035`, exact search ranked the gold chunk
  first; HNSW at ef 200 did not return it in its top 100 at all. The greedy walk never reached it.
- **Fusion hides most ANN loss.** Dense recall@10 dropped up to 4 points at ef 100; fused recall@10
  moved less than 1 point, because BM25 often finds the same document.
- **Postgres needs watching.** With a 1.6 GB fp32 index and 1.5 GB of shared_buffers, queries read
  from the OS cache and P95 rose to 100+ ms; at one ef value the planner switched to a sequential
  scan (exact, 324 ms). Check `EXPLAIN` and size memory to the index.
- **Filters:** pgvector halfvec at ef 100-200 lost 4-6 points of overlap@10 when filtered to one
  source; OpenSearch lost about 1 point. Both recovered at ef 400.

---

## 8. Interview questions with model answers

**Q1. Exact search takes 5 ms. Why use HNSW at all?**
At 208K vectors we don't strictly need it. Exact search reads every vector, so cost grows
linearly: ~50 ms and 8.6 GB at 2.1M chunks, minutes and hundreds of GB at 100M. HNSW visits a
few thousand vectors per query instead of millions, so latency stays near-flat and the box
can serve far more queries per second. We choose it for the full corpus and for a real store's
filters and updates, and we keep exact numpy search as the ground truth for ANN recall.

**Q2. What is the difference between ANN recall and retrieval recall?**
ANN recall compares the index's top k with exact search's top k. Retrieval recall compares
our results with labelled gold documents (0.865 fused on dev). An index with ANN recall 0.99
can lower retrieval recall slightly, never raise it. We report both.

**Q3. M vs ef_search: which do you tune at query time, and why?**
ef_search. It is a per-query setting, needs no rebuild, and moves recall and latency
directly. M and ef_construction are baked into the graph; changing them means rebuilding.
So: pick M and ef_construction once (e.g. 16-32 and 100-256), then sweep ef_search on dev
until ANN recall@300 plateaus, and choose the knee.

**Q4. We retrieve 300 candidates per retriever. What does that mean for HNSW?**
ef_search must be at least 300, far above defaults (pgvector 40, OpenSearch faiss 100).
Old pgvector silently returned at most ef_search rows. In OpenSearch k applies per segment, so
segment count matters too. Deep retrieval makes HNSW slower than a top-10 benchmark suggests.

**Q5. How much RAM for 2.1M 1024-d vectors with HNSW, fp32 vs fp16 vs int8?**
OpenSearch formula 1.1 × (bytes_per_dim × d + 8 × M) per vector, M = 16: fp32 4,646 B → 9.8 GB;
fp16 2,394 B → 5.0 GB; int8 1,267 B → 2.7 GB; 1-bit 0.6 GB. Times (1 + replicas). The graph is
only ~3% at 1024-d, so precision is the memory lever, not M.

**Q6. What happens to recall when you add a restrictive filter?**
With post-filtering it collapses: HNSW finds the nearest ef chunks overall, then the filter
removes most of them. pgvector's example: a 10% filter with ef_search 40 leaves ~4 rows. Fixes:
filter during traversal (OpenSearch efficient filtering, Qdrant filterable HNSW), iterative
scans (pgvector), or exact search over the filtered rows when they are few.

**Q7. Why inner product and not cosine?**
Voyage vectors have length 1, so cosine = dot product and L2 gives the same ranking. Inner
product skips the normalisation work. Risk: if a vector is ever not normalised (e.g. after
Matryoshka truncation), inner product goes wrong; cosine would not. So we re-normalise
anything we truncate.

**Q8. When would you choose IVF over HNSW?**
When build time and memory matter more than the best speed/recall: IVF builds faster and uses
less memory (pgvector README says this directly), and combines with PQ for huge compression.
Downsides: needs training on representative data, and recall depends on nprobe. HNSW has no
training step and better speed-recall, at the cost of slower builds and more memory.

**Q9. How would you cut memory 4-8x without losing much quality?**
int8 or binary quantization of the index, with oversampling (e.g. 2-3x) and rescoring on full
vectors kept on disk. Optionally truncate to 512 Matryoshka dims and re-normalise. Then
measure retrieval recall@10 on dev against the fp32 baseline before accepting it.

**Q10. Why does segment count matter in OpenSearch?**
Each Lucene segment has its own HNSW graph. A query searches every segment's graph and merges
the results, so 20 segments ≈ 20 searches. After a bulk load, force-merge to one segment per
shard, then warm up the graphs into memory.

---

## Sources

- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs*: https://arxiv.org/abs/1603.09320
- OpenSearch, methods and engines (defaults, space types, memory formulas):
  https://docs.opensearch.org/latest/mappings/supported-field-types/knn-methods-engines/
- OpenSearch, memory-optimized vectors (half_float, byte, binary formulas):
  https://docs.opensearch.org/latest/mappings/supported-field-types/knn-memory-optimized/
- OpenSearch, faiss scalar quantization:
  https://docs.opensearch.org/latest/vector-search/optimizing-storage/faiss-scalar-quantization/
- OpenSearch, disk-based vector search:
  https://docs.opensearch.org/latest/vector-search/optimizing-storage/disk-based-vector-search/
- OpenSearch, k-NN query (method_parameters, rescore):
  https://docs.opensearch.org/latest/query-dsl/specialized/k-nn/index/
- OpenSearch, filtering: https://docs.opensearch.org/latest/vector-search/filter-search-knn/index/
- OpenSearch, approximate k-NN (per-segment indexes):
  https://docs.opensearch.org/latest/vector-search/vector-search-techniques/approximate-knn/
- OpenSearch, search performance tuning:
  https://docs.opensearch.org/latest/vector-search/performance-tuning-search/
- OpenSearch, score-ranker (RRF) and normalization processors:
  https://docs.opensearch.org/latest/search-plugins/search-pipelines/score-ranker-processor/ ,
  https://docs.opensearch.org/latest/search-plugins/search-pipelines/normalization-processor/
- pgvector README and changelog: https://github.com/pgvector/pgvector ,
  https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md ,
  v0.8.0 README (filtering example, storage sizes):
  https://github.com/pgvector/pgvector/blob/v0.8.0/README.md
- faiss wiki: https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index ,
  https://github.com/facebookresearch/faiss/wiki/Indexing-1M-vectors
- Voyage AI: https://docs.voyageai.com/docs/embeddings ,
  https://docs.voyageai.com/docs/flexible-dimensions-and-quantization ,
  https://docs.voyageai.com/docs/faq
- Qdrant: https://qdrant.tech/documentation/concepts/indexing/ ,
  https://qdrant.tech/documentation/guides/quantization/
- LanceDB: https://docs.lancedb.com/indexing/vector-index
- DiskANN (NeurIPS 2019):
  https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html ,
  https://github.com/microsoft/DiskANN
- ScaNN (ICML 2020): https://arxiv.org/abs/1908.10396 ,
  https://github.com/google-research/google-research/tree/master/scann
