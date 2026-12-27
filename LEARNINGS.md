# Learnings, challenges and trade-offs

What surprised us, what went wrong, and what we gave up for what. Decisions with their options are in `DECISIONS.md`, numbers in `EVALS.md`.

## Judging answers

### 1. 98% agreement with a human hid a judge that missed a third of wrong citations
- **What happened:** The cheap judge agreed with the owner on 50 of 51 citations. Only one of those citations was wrong, so a judge that always says "fine" would score the same. On 46 errors that we planted, it caught 29 (63%).
- **Learned:** Agreement says little when almost every label is the same. Test a judge on cases that are known to be wrong, with untouched ones mixed in so that rejecting everything does not pass.
- **See:** E2, E3.

### 2. The judge saw the error and still gave the wrong verdict
- **What happened:** It wrote "the document says `resume_token`, not `session_id`" and answered "partial", which our metric counts as good. The prompt never said that a different name is a contradiction.
- **Learned:** Read the judge's reasons, not only its verdicts. Saying this in the prompt raised it to 94% on fresh errors for $0.06; a judge costing 10 to 26 times more was not needed.
- **See:** E3, E4.

### 3. A test set stops being a test once you have read its failures
- **What happened:** The new prompt scored 91% on the errors that we had used to write it. We did not count that, and wrote 50 new errors from other questions with the pass mark fixed beforehand.
- **Learned:** Prompts overfit like models do. They need the same split between development and test.

### 4. Popular evaluation frameworks can raise scores silently
- **What happened:** In their source code, RAGAS divides by the verdicts that came back, so a skipped claim raises the score. DeepEval passes "borderline" claims by default.
- **Learned:** Read how a metric is computed before quoting it. In our judge a failed call is an error, never a score.
- **See:** D15.

### 5. Cheap judges have a direction to their mistakes
- **What happened:** On sentences where the three judges disagree, the cheap one usually calls a supported sentence unsupported, even where the document has the same words.
- **Learned:** Its faithfulness score reads somewhat low. Comparisons between our own configurations still work as long as the judge stays the same. This is not fixed.
- **See:** E2.

### 6. A metric's practical ceiling can be below 1
- **What happened:** For context recall we also scored the gold documents themselves and got 0.90, and shuffled documents, which got 0.00.
- **Learned:** Run a best case and a worst case first. Without them, 0.56 for BM25 looks worse than it is. (Parked until Gate B, not yet in `EVALS.md`.)

### 7. The gold data is not perfect either
- **What happened:** The benchmark's questions and labels were written by language models. 159 dev facts are rules such as "the answer must not say ...", which an empty answer also satisfies.
- **Learned:** Look at gold labels before trusting a score built on them. Context recall leaves out facts that only forbid something.

## Data and retrieval

### 8. Find out which half is broken before improving either
- **What happened:** The baseline answers 59% of questions correctly. Split by what search found, it is 97% when every needed document was there and 2% when none was.
- **Learned:** A better prompt or a bigger answering model could gain almost nothing here. The work belongs in search (E5).

### 9. An answer can be cited, faithful and wrong
- **What happened:** Asked for the mechanism that holds back a release, we named "traffic-lease" and cited a real document that describes it. The right answer was TrafficEscrow, in a document that search missed.
- **Learned:** Faithfulness and citation precision only compare the answer with what was retrieved. They cannot see a wrong document, so always report them next to correctness (E5).

### 10. The easy download had lost the metadata
- The Hugging Face export has only title and content. Authors, dates and channels are in the repo's original JSON files, and we need them for filters and citations (D10).

### 11. Reproduce a published number before trying to beat it
- Our BM25 gives 68.4% document recall@10, the same as the paper, and all eight question types match to one decimal. Without that, a later gain could have been a bug in our harness (E1).

### 12. A reranker cannot rescue what search never found
- The right documents are in BM25's top 50 only 78.7% of the time, so a perfect reranker on top of it stops there. Questions worded differently from the documents do worst: 42.7% at k=10. That is the case for adding semantic search (E1).

### 13. Check the cause of a failure, do not guess it
- We first explained one miss as "hidden behind similar calls". The results showed CRM records of other customers above it. The explanation sounded right and was wrong.

### 14. Small data bugs hide in real text
- Four document ids are each shared by two different documents, and one question needs both. Some answers contain Unicode line separators, which Python's `splitlines()` treats as line ends, so reading saved answers broke until we split on `\n` only.

### 19. The original files carried the benchmark's answer key
- **What happened:** To imitate a messy company, the benchmark moved documents into wrong folders on purpose, and its JSON files still say so (`original_location`, `dataset_noise_document`). A quieter leak: the record's own `channel` or `space` names the old place, so comparing it with the folder reveals the moved ones (22,388 of 22,415 moved Slack threads).
- **Learned:** A real company has no such labels, so using them would raise our scores dishonestly. Metadata is chosen by name, never copied wholesale, and a document's location is only the folder it is in.

### 20. Slack dates cannot be trusted
- 127,457 Slack threads (45%) are dated after 2030, up to 2513, and often disagree with dates in their own text. Filtering or preferring recent Slack threads by date would act on noise. Other sources are mostly plausible.

### 21. "No word was lost" does not mean "parsed correctly"
- A check over all 511,958 documents compares words before and after parsing, and finds almost nothing lost. It cannot see a message credited to the wrong person. For that, 25 unseen documents per source were read, in shortened form, by subagents: no wrong authors, and wrong splits in 0 to 3 of 25.

### 22. "Lossless" depends on what you compare with
- **What happened:** Against the text the benchmark searches, parsing loses almost nothing. Against the full original records it dropped whole fields: one call's SOC2 checklist task, with its owner and due date, is nowhere in the searchable text. The owner's question "is this lossy?" found it, not our check.
- **Why the benchmark leaves such fields out:** A language model picked the content fields of each document on its own, told to keep them few when in doubt (`src/utils/field_labeling.py` in their repo). So the same field is text in one call and missing in the next.
- **Learned:** Say what a loss check compares. The fields are now kept, apart from the searchable text.

### 23. Ties are a result too
- **What happened:** Fixed windows, whole-message chunks and topic-based chunks scored within 2 points of each other on every search, with intervals of about ±3 points. 282 questions cannot separate them.
- **Learned:** When the numbers tie, decide on what they do not measure (here, clean citations and the cost of building), and say so.

### 24. Small embedding models can lose badly to keyword search
- bge-small found a gold document in the top 10 for 0.65 of dev questions, BM25 for 0.80. The questions reuse the documents' own words, and BM25 rewards that. Qwen3 0.6B closed most of the gap on a smaller sample (E8). Fusing a weak search with a strong one can even lower recall@10.

### 25. A title in front of every chunk is cheap and worth it
- Without the title, chunks lost about 5 points of answer words in the same budget. A Slack message cut away from its thread does not say which channel or incident it belongs to.

### 26. Fusion only helps when both searches are good
- On the same 50K chunks, fusing BM25 with bge-small lowered recall@10 (0.804 to 0.788); fusing it with voyage-4-lite raised it (0.804 to 0.865). Reciprocal rank fusion gives both lists equal weight, so a weak list pushes good keyword hits down. The gain came mostly from "semantic" questions, which reword the document (BM25 0.587, fused 0.680), and they are still 24 of the 29 misses.

### 27. A sample flatters every model
- voyage-4-lite's fused recall@10 was 0.952 on 8,000 documents and 0.865 on 50,000. More documents means more near-misses to rank above the gold one. The sample is good for ranking models against each other, not for promising a number.

### 28. Approximate search can miss the best answer outright
- With HNSW at ef_search 200, 6 dev questions lost a gold document from the dense top 10. In 4 of them exact search had ranked the gold chunk first, and HNSW did not return it in its top 100 at all. Raising ef_search to 400 brought overlap with exact search to 0.995 for about 1 ms more. Measure ANN recall against exact search; do not assume misses are near-ties.

### 29. The vector store mattered less than its memory settings
- In 16-bit floats, OpenSearch and pgvector tied on quality (overlap@10 0.995 at ef 400) and speed (P95 10-11 ms). The surprises came from memory: pgvector's fp32 index did not fit in its cache and its P95 rose tenfold, Postgres's planner once chose a full scan, and OpenSearch was killed when both ran out of Docker's 8 GB during a build. Docker's own 16 GB disk also filled up. Size memory and disk to the index before comparing speed.

### 30. The question's embedding call costs more than both searches
- Through the server, k-NN takes 15 ms at P50 and BM25 (top 300) 29-37 ms, but embedding the question at Voyage takes about 350 ms (E9, E12). The vector store choice moved latency by a millisecond; the network call to the embedding model moves it by a third of a second. Gate G should look at caching question vectors or a local query model before tuning the index.

### 31. Tuning fusion weights fitted noise
- Weighted RRF over 28 settings peaked at exactly plain RRF's recall@10 (0.864). With 5-fold cross-validation, the folds picked four different settings and scored 0.020 lower on the questions they had not seen. A flat grid with a peak at the default is a sign to stop tuning. Without the held-out folds, the best grid cell would have looked like a free gain (E13).

### 32. The reranker moved the right document to the top, not only into the top 10
- Voyage rerank-3-lite on the fused top 100 raised recall@10 by 7 points but MRR by 15 (0.775 to 0.927), and semantic questions from 0.680 to 0.893. The bigger rerank-3 was no better and slower, and two open rerankers on the laptop GPU were weaker and took 3.5-5.5 s per question. A cross-encoder reads the question and the chunk together, so it catches rewording that both searches miss (E13).

### 33. A reranker scores each chunk against the whole question
- It pushed a gold document out of the top 10 in 14 dev questions, mostly multi-part ones: a document that answers one part (an SLO policy, an owner mapping) ranks below near-duplicates of the main incident that match more of the question. Splitting such questions into parts is the next thing to try. The dataset's planted near-duplicates also fool it (`qst_0256`: gold from 4 to 37) (E13).

### 34. Metadata helped search reach deeper; the reranker made it count
- A one-line header (source, dates, labels, fields) in front of every chunk barely moved fused recall@10 but raised recall@50 (0.941 to 0.952). With the reranker also reading it, MRR rose 0.017 (E15). In `qst_0190`, BM25 with the header ranked the gold page 41 instead of outside the top 300; the reranker put it first. BM25's analyzer splits "2026-02-18" into three tokens, so "February" never matches; only the reranker understands dates. Long headers hurt broad questions ("incident" matching every incident's header).

### 35. Extra fields change what the model reads, not what search finds
- Adding call action items and pull request commits to the chunks left recall unchanged but raised facts in 5,000 by 0.011 on the 64 questions they touch (E14). Measure the text the answer is built from, not only whether the right document was found.

### 36. After the reranker, search time is the reranker
- On test, BM25 and k-NN together take 31 ms at P50; the reranker takes 653 ms at P50 and 2.2 s at P99, 95% of retrieval time, and the question embedding adds about 350 ms more (E16). Both are network calls to Voyage. Gate G should start there: rerank fewer chunks, cache, or host a model, and measure what each costs in MRR.

## Answers and citations

### 37. Asking for quotes while answering made the answers shorter
- Every variant that wrote a word-for-word quote with each sentence lost 2-4 points of correctness and 2-3 of completeness against the plain prompt, at 93-97 words instead of 132 (E18-E20). A completeness rule, more effort and leave to infer each won part of it back, never all of it. A format that makes each claim costly to back up gets fewer claims.

### 38. Leave to infer brought back conclusions, and also wrong links
- B2 hedged conclusions no single passage states, such as a cause in one block and its effect in another (25 of 96 facts lost on the questions it got wrong). A rule allowing conclusions from several quotes fixed 13 of its 21 losses, but faithfulness fell back from 0.935 to 0.910: the same leave let it tie a date to the wrong plan (`qst_0121`) (E20).

### 39. Cite after writing, not while writing
- Finding quotes for an answer that is already written kept correctness at 0.810 and gave 90% of cited sentences an exact snippet, for $0.27 per 300 answers (E21). A missing quote is not an error detector: only 9% of the unquoted sentences were unsupported. Long answers ran out of tokens, so the quote call needs splitting.

### 40. A prompt rule did not stop answers about the wrong company
- With the gold documents hidden, the E17 prompt gave 4 of 40 confident wrong answers, built from a similar company or incident. A near-match check gave 4 again, and so did a strict one. Each run had 4, but 7 questions took turns, and 6-10 questions flipped between refusing and answering from run to run. Leave to "name the closest match" made it worse: the model described near matches instead of declining. Measure rerun noise before reading a change of one or two answers (E22-E24).

### 41. Rerunning the same system moved correctness 3.7 points
- Five runs of the unchanged E17 system scored 0.783 to 0.820 (E25). Gate F's rule, "within 2 points of E17", was smaller than this spread, and each B variant was run once. Paired intervals resample questions but not answers. Before comparing two prompts on one run each, run one of them twice. The regression suite therefore asks for pass^5 and sets its bar from a run left out, not from 100%.

### 42. Checks traded hallucinations for false refusals almost one for one
- On 282 dev questions with their gold hidden, a conditions verifier after the answer (V) and a sufficiency judge before it (S) each cut confident wrong answers by about 15%. Each roughly doubled false refusals on normal questions (9 → 17-19) and cost 2 points of correctness (E26, E27). Two reruns of the unchanged system differed by 5 points in wrong answers, more than either check removed. The wrong answers that remained came from contexts that even S called sufficient or conflicting: near duplicates that fit the question's description. A check can only move along the trade-off; it cannot see an error the text does not show. Effort medium did not help either.

### 43. Act on the conflict, do not hide it
- After two checks failed (learning 42), their notes showed that the check before the answer had already seen the problem. In 9 of the wrong answers it said "conflicting", and the answer then picked one version anyway. Routing on that verdict, so that the answer lists the candidates with their citations, halved the wrong answers. False refusals stayed the same, and correctness fell 1 point (E28). The signal was in the pipeline; the policy threw it away. Read a check's reasons before tuning its threshold.

### 44. "The gold document was in the context" is not "the answer was in the context"
- Benchmarks label documents, so recall, precision and our refusal report all counted a document as present when any chunk of it was. A chunk judge showed that gold documents were in the context for 93.4% of questions, but only 77.6% of answer facts were. 30% of gold-document chunks shown held nothing the answer needed, and 3 of the 6 "false refusals with the evidence present" never saw the chunk with the answer (E29). Measure at the unit the model reads.

## Latency and load

### 45. A metric can fall on test for a reason the change did not cause
- Faithfulness was 0.910 on dev and 0.869 on test (E30). It was as low on the 160 answers D29 never touched (0.874), so the split, not the route, explains it. Compare the touched and untouched questions before blaming the change.

### 46. A P99 over 100 requests is the slowest one or two
- At 12 users the ttft P99 rested on 1-2 requests out of about 100, and it was already 11.8 s at 2 users (E31). The step from 8 to 12 users was partly noise. Read a tail with its count, and do not tune against one slow request.

### 47. Start the slow check with the answers, not before them
- S2 ran before the answer, so its tail added to the wait for the first token. Starting S2 and both answers together (A3) kept the ttft P99 at 7.7-9.9 s from 1 to 24 users and raised capacity from 0.69 to at least 2.56 questions a second (E31, E32). The price is the answer we throw away: +29% per question.

### 48. A closed-loop load test cannot fail its latency rule
- Every step "passed" with the paid APIs faked, because users who wait send fewer requests (coordinated omission). The real limit showed as throughput that stopped rising at 32 users, about 3.1 questions a second (E33). Read the throughput curve, not only the pass marks.

### 49. Fake the paid APIs to find your own bottleneck
- With the APIs faked, the limit was our server: FastAPI gave each of about 90 streamed events its own trip through a 40-thread pool, while threads waited on S2 and quotes (E33). An async request path removed it; throughput then grew with users up to 16.3 a second, and the next sign was OpenSearch on the same laptop (E34).

### 50. A per-minute token limit is a bucket
- Real Anthropic calls handled 7.5 questions a second, above the paper ceiling of about 5.4, because a 30 s burst fits in a limit that refills continuously (E35). Sustained, it would be refused within a minute or two. A load step shorter than the limit's window cannot test it.

## Permissions

### 51. Filter by permission before ranking, not after
- Filtering the top results after the search left a one-group guest with no chunks at all in 60% of pairs (E36). Filtering inside both searches kept every matching chunk, but filtered HNSW found fewer true neighbours at depth (0.954 → 0.837-0.864) unless `ef` was raised to 1,600. Broad users barely noticed either way, so test with the narrowest user (D33).

### 52. A fix can remove a protection you did not know you had
- Raising filtered k-NN's beam from 400 to 1,600 lifted broad users' recall@300 from 0.84-0.86 to 0.95-0.97, and lowered narrow guests' from 0.993 to 0.979 (E48). At 400 their walk returned fewer than 300 hits, so OpenSearch quietly searched exactly; at 1,600 it no longer fell short. Measure every kind of user after a change, and turn an accidental fallback into an explicit rule: exact search under 20,000 permitted chunks.

## The full corpus

### 53. The subset's winner still won on all 512K documents, by less
- The same stack lost 12-13 points of recall@10 on the full corpus, mostly before the reranker: gold documents outside the fused top 300 rose from 24 to 63 of 454 on dev (E37). It still beat Phase 0's BM25 on the same corpus by 12 points on test, and the correctness gain from search (+8.5) matched the earlier projection (+7.5). Choosing on a subset worked; reporting from it did not.

### 54. Two fixes for different misses add up
- Reranking 300 chunks instead of 100 lifts gold documents already ranked 101-300 (+4.4 recall@10). Query rewriting brings new ones into the 300 (+2.2). Together: +6.5, and semantic questions 0.613 → 0.813 (E38, E40). Giving the question half the fusion vote did not help. Find out where the gold documents are lost first, then pick the fix for that place.

### 55. Check the cheapest upstream number before paying for the rest
- HyDE's made-up passage found fewer gold documents than the question itself (top 10: 0.518 against 0.592), and it changed the fused top 300 for 4 questions out of 282 (E44). That free check stopped the idea at $0.16, before any rerank or judge run. A passage invented about a fictional company uses generic names and lands among same-topic documents.

### 56. Read the wrong answers before buying a bigger model
- In 39 of 80 wrong dev answers the answer's words were in the context; about 20 hedged although a block stated the answer (E43). Claude Sonnet 5.6 cost 19 times as much and moved that 39 only to 33, with correctness +1.8 inside the noise (E45). Adding metadata to the blocks did nothing either (E39). The habit came from the prompt, not the model's size.

### 57. The caution that costs correctness is the caution that stops wrong answers
- A rule to commit to what a block states raised correctness 3.2 points (lower bound 0) but turned partial answers into confident ones when the evidence was hidden: 64 wrong full answers against 40 and 51 for two runs of the plain prompt (E46). One prompt cannot tell "the evidence is there" from "the evidence is missing". Writing the pass rule before the run kept a +3.2 from being adopted.

### 58. Check the judge on the answers the system gives now
- On baseline answers the judge matched the owner 27 of 30 times; on the final system's hedged answers, 24 of 30 (κ 0.61). It failed 5 answers that gave the gold fact and added a caveat (E47). That moves correctness by under a point, but 3 of the commit rule's 16 gains were these false rejects, not fixes. A judge calibrated on old answers can drift when the answers change.

## Cost and working method

### 15. Measure tokens on a small pilot before planning a budget
- An early estimate put judging at about $21 against a $15 cap. Twenty pilot questions gave real token counts and a plan of $10.24.

### 16. Batch is half price, but has no promise of finishing
- One batch expired after 24 hours with 102 of 315 calls undone. Because every verdict is cached, only those were paid for again. Use live calls when someone is waiting.

### 17. Reruns are what break an estimate
- Context recall cost $1.09 instead of about $0.50, because it was run again after a prompt change. Estimate the reruns too.

### 18. Make the human's job small
- The first labelling file had over 50,000 words. A page that shows only the relevant parts brought it to about 18,700, and 30 answers were actually labelled.

## Trade-offs

| We chose | Over | Gained | Gave up |
| --- | --- | --- | --- |
| Our own judge (D15) | RAGAS, DeepEval, TruLens | A score per citation, half-price batch, visible errors | Time, and we own the bugs |
| Anthropic answers, OpenAI judges (D6) | One provider | Less risk of a judge favouring its own family | Two keys and two budgets |
| OpenSearch k-NN for vectors (D22) | pgvector, Qdrant | BM25, vectors and filters in one service; recall holds under filters | A JVM to feed; slow JSON loading |
| Rerank the fused top 100 with rerank-3-lite (D23) | No reranker, top 50, a local model | +7 points recall@10, +15 MRR | About 0.6 s per question, P99 2.1 s, another dependency on Voyage |
| Metadata header in BM25 and the reranker (D25) | No header; header in the vectors | MRR +0.017; time and source words match | 34% more reranker tokens; broad questions can lose |
| A 50K subset for experiments (D2) | All 512K documents each time | Cheap, fast comparisons | Scores that are too optimistic; the winner is re-run on everything |
| 300 dev / 200 test (D4) | More dev questions | An honest final number | Wider error bars on both |
| 30 hand labels (D11) | 100 or more | Feasible for one person | Cannot separate judges that are 1 or 2 answers apart |
| "Partial" support counts in citation precision | Only full support counts | Accepts sentences that need several sources | Depends on the judge telling "partial" from "contradicts" (learning 2) |
| S2 and both answers started together (A3, D30) | S2 first, then the answer | ttft P99 −29% at 12 users; capacity 0.69 → 2.56+ questions a second | +29% cost per question: one answer is thrown away |
| An async request path (D31) | Sync generators in FastAPI's thread pool | Throughput that grows with users, 16.3 a second with fakes | A rewrite of the server and its tests |
| Query rewriting + rerank top 300 on the full corpus (D34) | The subset's stack unchanged; HyDE | Recall@10 +6.5 dev, +3.9 test; correctness +6.4 dev | A Haiku call first and 3x reranker tokens; retrieval P50 1.9 → 4.6 s |
| Haiku 5.5 for answers (E45) | Sonnet 5.6 | 1/19 of the answer cost, P95 7.6 s against 11.0 s | +1.8 correctness that may be noise; +4.3 completeness |
| A cautious answer step (D36) | A rule to commit to the stated answer | Fewer confident wrong answers when evidence is missing | About 20 hedged answers that were right in the context |

## Known limits
- Planted errors were written and checked by Claude, so they are its idea of realistic errors. The answers are also Claude's.
- The hand labels come from one person.
- The judges run at low reasoning effort, while the paper used GPT-5.4 at medium.
- The owner's labels on hedged answers (E47) are 30 answers from one person, on correctness only.
- Load tests ran on one laptop before D34, so they do not time today's slower retrieval under load.
