# Enterprise Search with Citations

Question answering over the internal knowledge of one simulated company, Redwood Inference, where every answer points back to its evidence.

## Language

**Document**:
One item from a source: a Slack thread, an email thread, a ticket, a page, a pull request, a CRM record or a call transcript.
_Avoid_: file, record, page

**Source**:
One of the nine systems a document comes from, such as Slack or Jira.
_Avoid_: using "source" for a cited document

**Chunk**:
A passage of one document that is searched and shown to the answering model as a unit.
_Avoid_: passage, snippet, node

**Citation**:
A link from one sentence of an answer to a chunk, plus the quote that supports it.
_Avoid_: reference, source link

**Quote**:
Words copied exactly from the cited chunk.
_Avoid_: excerpt, snippet

**Gold document**:
A document the benchmark marks as required to answer a question.
_Avoid_: relevant document, expected document

**Answer fact**:
One atomic statement the benchmark says a correct answer should contain.
_Avoid_: claim (a claim is made by our answer)

**Claim**:
One sentence of our answer that states something checkable. It is supported or unsupported as a whole.

**Document recall@k**:
The share of a question's gold documents found among the top k distinct documents retrieved.
_Avoid_: plain "recall"

**Context recall@k**:
The share of a question's answer facts whose information is found in the top k chunks retrieved. Facts that only forbid something are left out.
_Avoid_: using it for document recall, which counts documents and not facts

**Unanswerable question**:
One of the benchmark's 20 questions whose answer is not in the corpus.
_Avoid_: info-not-found question, no-answer question

**Hidden-evidence question**:
An answerable question whose gold documents we deliberately hide from search, so the right response is "I don't know".
_Avoid_: calling it an unanswerable question

**ACL** (access control list):
The principals allowed to read one document. Its chunks inherit it. Our corpus has none, so ours are derived from each document's channel, mailbox, project, space, repo or drive.
_Avoid_: permissions list, sharing settings

**Principal**:
Someone an ACL can name: one user, a group (such as the members of a private channel), or everyone in the company.
_Avoid_: role, identity

**Permitted chunk**:
A chunk whose document's ACL names the asking user, a group they belong to, or everyone. Any other chunk is a forbidden chunk for that user.
_Avoid_: visible chunk, allowed chunk

**Leak**:
A forbidden chunk reaching the user in any form: a search result, the answering model's context, a citation, a quote or an opened document.
_Avoid_: using "leak" for a document the user may read but did not need
