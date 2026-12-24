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
