# Phase 3 interview answers

Model answers for questions on generation with enforced citations. The numbers are from `EVALS.md` (E17-E21) and `DECISIONS.md` (D27). All are on the 300 dev questions over the 50K-document subset, judged by gpt-6-luna. Say the answers in your own words; the numbers are what make them credible. The five end-of-phase questions will be added when Phase 3 ends.

## Gate F: citation enforcement

### 1. Why did "generate, then cite" (D) keep correctness when "cite while generating" (B) lost it?

**Answer.** In B, each sentence had to arrive with a word-for-word quote. That makes every claim expensive: the model has to find a passage that says exactly this before it may say it. So it said less.
- B answers had 93-97 words against 132 for the plain prompt.
- Correctness fell 2-4 points and completeness 2-3 points, with intervals below zero for completeness in every variant (E18-E20).
- It also hedged conclusions that no single passage states. In `qst_0152`, the cause (a flapping uplink) is in one block and its effect in another, and B2 wrote "root cause unconfirmed".

In D, the answer is the plain E17 answer, written with block numbers only. A second call then looks for a passage in each cited block that supports the sentence. The quote requirement can no longer change what the answer says, so correctness stays 0.810 by construction. The two jobs are split: writing the best answer, then showing the evidence for it.

**Be honest about.** D does not make the answer more faithful. Faithfulness stays at 0.910, exactly E17's. B2 at medium effort reached 0.943 because writing with quotes does keep the model closer to the text. We traded 3 points of faithfulness for 2 points of correctness, 2.4 of completeness and 11 s of latency.

### 2. If the second call finds no quote for a citation, does that mean the sentence is wrong?

**Answer.** No, and we measured it. Of the sentences D left without a quote, only 9% were judged unsupported. The LLM verifier from E18 was a better detector at 21% precision, and still a weak one.

Most unquoted citations fall into three groups:
- **Absence statements,** like "the blocks do not map each recommendation to a metric" (`qst_0183`). The statement can be true, but no passage can be quoted for something missing.
- **Near misses:** a quote with a capital letter where the chunk has a small one (`qst_0076`), the block's title line, or a light paraphrase. 49 quotes failed this way.
- **Long answers that ran out of tokens:** `qst_0440` (76 sentences) and `qst_0447` (59).

So in the app, a missing quote shows as "no exact passage found", with a link to the chunk. It does not mean "this is false". Catching false sentences is a different job, done by faithfulness work ("I don't know" behaviour, recency, query rewriting), not by the snippet layer.

### 3. The snippet call has P95 13.3 s. How would you cut it in half?

**Answer.** The tail comes from long answers, not from the typical one. The median call returns 328 tokens in 1.9 s. The slow calls are answers with 20-60 citations, where the model writes thousands of tokens of quotes one after another, and 2 of them did not finish in 8,000 tokens.

1. **Split by sentences and run in parallel.** Send groups of about 8 sentences, each with only the blocks they cite, as separate calls at the same time. Time then follows the largest group, not the whole answer, and no call runs out of tokens. This is planned for Phase 4.
2. **Stream per sentence.** Show each snippet as soon as its group returns, so the first snippets appear in about 2 s, whatever the answer length.
3. **Try without the model first.** Search the cited chunk for the sentence's longest matching span (string matching, no API call), and call the model only where that fails. This is cheap, but untested.

Because the answer streams first (P95 7.2 s) and snippets fill in after, this latency does not delay the first token. Gate G will measure it end to end.

### 4. 90.2% only just cleared the 90% bar. How much do you trust it?

**Answer.** Not much as a precise number, and I say so in D27.
- **It is a narrow pass.** One more truncated answer could have put it under 90%.
- **There was selection on dev.** We tried five quote variants and two checks on the same 300 dev questions. Picking the best of seven tends to flatter it.
- **What makes it more robust than it looks:** the bar was set before the run, and the main failure has a known cause. Without the 2 truncated answers, the figure is 95.3%. Correctness is not at risk at all, because D does not change the answer text.

The test set will be run once at the end of Phase 3, with the rules fixed, and reported as it comes out. If it lands below 90%, the fix is the batching from question 3, not a new prompt tuned on test.

**What an interviewer is really checking.** That you know a number chosen after many tries on the same data is an optimistic estimate, and that you have a held-out set you have not touched.

## End of Phase 3: answers, refusals and near matches

### 1. Prompt-only citations were already 97.7% precise. Why add a quote call, and why did precision fall to 0.906 under the strict rule?

**Short answer:** the quotes are for the reader, not for the metric. The drop comes from a stricter metric; the system did not get worse.

- **Why quotes:** a citation `[3]` points at a 400-token chunk. In the app, the user should see the exact sentence that supports the claim, highlighted. That needs a span that is word for word in the source. A chunk number cannot be highlighted.
- **Why a second call:** writing quotes while answering (B) cost 2-5 points of correctness, because the model wrote shorter, more cautious answers. Finding them after the answer (D) leaves the answer text, and so its correctness, unchanged.
- **Why 0.906:** the judge's rule changed. Before, a citation passed if the chunk supported the sentence. Now it also needs a quote that is word for word in the chunk, and a missing quote fails without a judge call. So 0.977 and 0.906 measure different things.
  - Most of the drop is 2 very long answers (56 and 44 cited sentences) whose quote call ran out of tokens. Without them, precision is 0.942.
  - On test, it is 0.943.
- **What a missing quote is not:** evidence that the sentence is wrong. Only 9% of unquoted sentences were judged unsupported. D shows evidence; it does not find errors.

**What the interviewer checks:** that you can tell a change in the system from a change in the metric, and that you keep the answer's quality and the evidence UX apart.

### 2. V and S both reduced hallucinations. Why reject them, and how did the candidates route avoid the same trade-off?

**Short answer:** V and S only decided *whether* to answer. The candidates route changes *what* the answer says.

- **V (a conditions verifier after the answer):** wrong full answers −15%, but false refusals 9 → 19, correctness −2.0.
- **S (a sufficiency gate before the answer):** wrong answers −13-15%, false refusals 9 → 17.
- **Why those were bad trades:** the hallucinations left are near duplicates. For example, `qst_0066` cites a matching apparel merchant with "<500 ms" where the gold says "<200 ms". From the text, a near duplicate looks like the real document. A gate tight enough to block it also blocks real answers whose wording differs (`qst_0185`: "about eight accelerators" against "8 H100 equivalents"). The gate moves you along one curve; it cannot see an error the text does not show.
- **What the notes showed:** S had already said "conflicting" for 9 of the wrong answers, and the answer still picked one ("The best match is Kairo…"). The signal was in the pipeline; our policy threw it away.
- **The route:** when S2 says several *different* things fit, the answer lists each candidate with its value and citation, and says the blocks do not settle which one is meant. That is not a refusal, so the refusal count does not move. It is also not a confident pick, so the wrong-answer count halves: 26 → 13 and 40 → 22 on hidden evidence. The cost is about 1 correctness point, because the judge does not credit a list when one item was right.
- **Why it suits enterprise search:** the user usually knows which customer or incident they meant, and the citations let them check in one click.

**What the interviewer checks:** that you can name the trade-off curve, and that you look for a design that changes the curve, not just a threshold on it.

### 3. What is the difference between "the gold document was in the context" and "the answer was in the context"? How did it change your false-refusal number?

**Short answer:** the benchmark labels documents, but the model reads chunks, and a long document is cut into many chunks. The gold document can be in the context while the chunk holding the answer is not.

- **Example:** `qst_0195`. The gold document was in the context, but "$31.6" is in chunk #3, which fell outside the 5,000-token budget. The model rightly said the blocks did not contain it. The document-level report called that a false refusal.
- **Size, on dev:** gold documents were in 93.4% of contexts, but only 77.6% of answer facts were. On test the figures are 95.7% and 81.1%. 30% of gold-document chunks shown held nothing the answer needed. Chunk precision@5 is 0.428 against 0.518 by document.
- **Refusals:** E17 had 9 refusals on answerable questions:
  - 6 had every gold document in the context;
  - only 3 had every answer fact in the chunks shown (judged by context recall).
  - So our real false-refusal rate was 3 of 288, not 6 or 9. The other 6 were the right call given what the model saw.
- **How it is measured:** the benchmark has no chunk labels, so an LLM judge marks each shown chunk as relevant given the gold answer. A free word-overlap check agrees with it on 92% of chunks, so it can stand in for the judge between runs.
- **Consequences:**
  - The remaining errors are partly a *context assembly* problem (budget, which chunks of a long document), not a prompt problem.
  - The partial route, which adds sibling chunks of a matched document, rescued 3 of those refusals. It also broke 4 other answers, so it is not on yet.

**What the interviewer checks:** that you measure at the unit the model actually reads, and that you can say when a metric's label granularity misleads.

### 4. D29 showed no measurable effect on the test set. How do you justify keeping it, and what is the risk of trying eight variants on one dev set?

**Short answer:** the test set did not measure what D29 is for. It measured D29's cost, and that stayed within noise. The honest status is "benefit shown on dev only".

- **Why test showed nothing:** on test, the retrieval finds the gold document 95.7% of the time, so near-duplicate hallucinations are rare: 9 wrong full answers of 200. A change that halves a rare event cannot be detected with 200 questions. The interval for wrong answers was −3.0 to +1.0 points.
- **What test did show:** correctness 0.830 → 0.815 (−4.0 to +0.5) and no new refusals. The cost is what we expected from dev, and it is small.
- **Why keep it:** it helps where the risk is real, when the right document is not in the index or permissions hide it. On the full corpus (D26) and with per-user ACLs, that happens more often, and a list of cited candidates is a safer failure than a confident wrong answer.
- **The risk of eight variants:** each try is another chance to fit dev-set noise. Five reruns of the *unchanged* system moved correctness by 3.7 points, and the two hidden runs differed by 5 points in wrong answers. Defences we used:
  - a rule fixed before each run;
  - paired intervals;
  - two hidden runs per variant;
  - one test run, at the end, reported as it came out.
- **What would settle it:** the same hide-the-gold experiment on the test split, about $0.70, run once with D29 already fixed. That measures, without tuning, exactly what D29 claims.

**What the interviewer checks:** that you do not oversell a dev result, that you know about multiple comparisons, and that you can design the one experiment that would confirm the claim.

### 5. What is the hidden-evidence set, and why is it better than the normal dev set for measuring wrong-document hallucinations?

**Short answer:** we take the gold documents' chunks out of each question's ranking and answer from what is left. Every answer is then about the wrong documents, and the right behaviour is to refuse or to say clearly what was found instead.

- **How it is built:** for each of the 282 answerable dev questions, every chunk of its gold documents is removed from the cached ranking. The next-best chunks fill the 5,000-token budget, and the same prompt answers. (D12 started with 40 questions; we extended it to all 282.)
- **Why normal dev is not enough:** with good retrieval, the gold document is almost always in the context. Near-duplicate errors are rare and mixed with other errors, so you cannot measure them with 300 questions. Hidden evidence makes the failure common, about 9-14% confident wrong answers, so a change of a few points can be seen.
- **What it simulates:** real situations, such as a document not indexed, a document the user may not see (ACLs), or a question about something that does not exist. The look-alikes are realistic, because the benchmark has many similar customers, incidents and proposals.
- **What we read from it:**
  - Correct refusals.
  - Partial answers that admit a gap.
  - Wrong full answers. These are the number to drive down.
- **Its pair:** the normal dev set measures the cost, through false refusals and correctness, because a change that only refuses more would look good on hidden evidence alone. Every rule we set had both a hidden and a normal condition.
- **Limits:**
  - A hidden answer can occasionally still be right, when a near duplicate holds the same fact (`qst_0033`).
  - It is built from dev, so a design tuned on it is tuned on dev. The test version is the confirmation.

**What the interviewer checks:** that you can build a stress test for a rare failure, and that you always pair it with a measure of the cost.
