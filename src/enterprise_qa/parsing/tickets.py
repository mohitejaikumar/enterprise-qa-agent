"""Parsers for record-like sources: Linear, Jira, GitHub pull requests and HubSpot companies.

All four are a set of named fields, so they share one way of making blocks:
- An entry with a named author ("2025-12-02 (Michael Nguyen): ...") is one comment block.
- Any other field is one section block, headed by the field name. That includes logs whose entries
  have only a time: single lines such as "19:25 UTC - Applied fix" mean little on their own.
- A long text field with clear internal headings ("Impact:", "## Plan") is one block per heading.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from enterprise_qa.parsing.base import (
    Block,
    ParsedDocument,
    Record,
    as_items,
    content_fields,
    field_heading,
    one_line,
    parse_time,
    pick,
    unique,
)

# --- who wrote an entry, and when ---

DATE = r"\d{4}[-/]\d{2}[-/]\d{2}"
ZONE = r"(?: ?(?:Z|UTC|GMT|CES?T|IST|BST|[PMCE][SD]?T)\b)?"
CLOCK = rf"~?\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:\.\d+)?)?(?: ?[AP]M\b)?{ZONE}"
CLOCKS = rf"{CLOCK}(?: ?[-–+] ?{CLOCK})?"  # a range, or an offset such as +05:30
TIME = re.compile(rf"(?:\bon )?\b{DATE}(?:(?:[T:]|,? (?:at |- )?){CLOCKS})?|(?<![\d:]){CLOCKS}")
LEADING_TIME = re.compile(rf"[\[(]?({TIME.pattern})[\])]?(?:\s*[-–—:|,]+\s+|\s+(?=[A-Z]))")
BULLET = re.compile(r"^\s*(?:[-*•–]|#{1,6})\s+")
MAX_HEADER = 90  # characters before the colon; longer is a sentence, not a name

# Words that make "Design review: ..." or "Next steps: ..." a topic and not a writer.
TOPICS = frozenset(
    """acceptance accepted action actions added addressed agreed alert alignment analysis answer
    approval approvals approved artifacts ask asks audit availability background before
    behavior benchmark benchmarking benchmarks blocked blocker blockers blocking budget burst
    by call canaries canary cause change changes check checkin checklist comment comments
    complete completed concern concerns conclusion confirmed consensus context created
    crit critique current decided decision decisions deep demo dependencies dependency
    deployed deployment discovery discussion dislike draft drafted drive email error
    escalation estimate evidence expected experiment experiments feasibility feedback final
    findings fireflies fix fixed follow followup followups future goal goals handoff hotfix
    hypothesis idea impact implementation implemented inbound info initial input integration
    intro investigation issue item items iteration kickoff known latency liked link linked
    links load log logs long medium meeting merge merged merging metrics milestone milestones
    mitigation mitigations monitoring motivation next note noted notes objection observation
    observations observed offer open opened outbound outcome outcomes outreach overage
    overview pass patch pending plan planned planning poc positive post posted postmortem pr
    prep pricing progress proposal proposed proto prototype prs question questions quote ready
    recommendation related reminder reply report repro reproduction request requested requests
    resolution resolved response result results review reviewed reviews risk risks rollback
    rollout root run scale scheduled scope scoping sent session shared short signoff signup
    simulation smoke spike started status step steps submitted suggestion summary sync target
    task tasks test testing tests thread timeline title todo todos topline trade
    tradeoff tradeoffs triage unresolved upcoming update updated updates uploaded uptime
    validation verified warn warning week workaround workshop""".split()
)
# A last word that makes it a writer after all: "Merge bot", "Integration Eng".
ROLES = frozenset("bot captain eng engineer lead leads maintainer manager reviewer team".split())
# Lower-case words that may appear in a writer's name: "Security team", "Ana de Souza".
NAME_WORDS = ROLES | frozenset(
    """admin al analyst and approver assignee author bin counsel customer da de del der di
    engineering infra la of ops oncall on-call owner platform reporter research rotation
    success support system the to van von & / + - – — -> →""".split()
)
REMARK = re.compile(r" (?:requested changes|approved|commented|comment|replied|reply|response)$")


def is_topic(words: list[str]) -> bool:
    parts = [part for word in words for part in re.split(r"[-/_]", word.lower().strip(".,"))]
    return parts[-1] not in ROLES and not TOPICS.isdisjoint(parts)


def is_name(text: str) -> bool:
    """Whether text can be a person, a team or a customer: "Priya", "QA", "Security team"."""
    words = text.split()
    return (
        0 < sum(word[0].isalpha() for word in words) <= 5
        and all(word[0].isupper() or word.lower() in NAME_WORDS for word in words)
        and any(word[0].isupper() for word in words)
        and not any(char.isdigit() for char in text)
        and not is_topic(words)
    )


def is_full_name(text: str) -> bool:
    """A first and a last name, such as "Liam O'Connor" but not "QA Lead"."""
    words = text.split()
    return 2 <= len(words) <= 3 and is_name(text) and not any(w.isupper() for w in words)


def outside_brackets(text: str) -> str:
    return " ".join(re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text).split())


def is_writer(text: str) -> bool:
    """`is_name`, also with a role in brackets. "Design review (Maya Chen)" names one too."""
    plain = outside_brackets(text)
    if is_name(plain) or ((said := REMARK.sub("", plain)) != plain and is_name(said)):
        return True
    inside = " ".join(re.findall(r"\(([^()]*)\)", text))
    is_long_enough = len(re.findall(r"[^\W\d_][\w.'’-]*", inside)) >= 2  # not "(ACST +09:30)"
    return 0 < len(plain.split()) <= 4 and is_long_enough and is_name(inside)


@dataclass(frozen=True)
class Entry:
    text: str
    author: str | None = None
    at: str | None = None


def split_head(head: str) -> tuple[str, str | None]:
    """`Maya Chen (QA) - 2026-03-10 09:12` -> (`Maya Chen (QA)`, `2026-03-10 09:12`)."""
    found = TIME.search(head)
    name = head[: found.start()] + " " + head[found.end() :] if found else head
    name = re.sub(r"[\s,–—-]+(?=[)\]])|(?<=[(\[])[\s,–—-]+", "", name)  # "(QA, )" -> "(QA)"
    name = " ".join(re.sub(r"\(\)|\[\]", " ", name).split()).strip(" -–—,|·@•*:")
    if re.fullmatch(r"\([^()]*\)|\[[^\[\]]*\]", name):  # 2025-12-02 (Michael Nguyen)
        name = name[1:-1]
    return name, found.group() if found else None


def is_header_line(line: str) -> bool:
    """A line with only a writer and a time: "2026-01-27 (Caleb Johnson)"."""
    name, at = split_head(line)
    return bool(at) and len(line) <= MAX_HEADER and is_writer(name)


def read_entry(text: str, known: frozenset[str] = frozenset()) -> Entry:
    """Separate the writer and the time from what they wrote, where the text starts with them.

    `known` holds first names from the record's metadata.
    """
    start = text[: MAX_HEADER + 2]
    for end in re.finditer(r":\**(?=\s)|\n", start):
        head = start[: end.start()]
        if head.count("(") != head.count(")"):  # the colon in "Customer (Acme: Ana Ruiz): ..."
            continue
        name, at = split_head(head)
        if is_writer(name) and (at or end.group() != "\n"):
            return Entry(text[end.end() :].strip(), name, at)
        break
    for end in re.finditer(r"\s[-–—]\s", start):  # "Maya Chen (QA) 2026-03-10 - Reproduced"
        name, at = split_head(head := start[: end.start()])
        is_known = is_full_name(outside_brackets(name)) and name.split()[0] in known
        if is_writer(name) and (is_known or (at and "(" in head)):
            return Entry(text[end.end() :].strip(), name, at)
    if (time := LEADING_TIME.match(text)) and not TIME.match(text, time.end()):
        return Entry(text[time.end() :].strip(), None, time.group(1))
    return Entry(text)


def starts_entry(entry: Entry, first: Entry, known: frozenset[str]) -> bool:
    """Whether text found inside a larger text is certain enough to be the start of a new entry."""
    if entry.author is None:
        return bool(entry.at and first.at and first.author is None)
    plain = outside_brackets(entry.author)
    return bool(
        entry.at
        or entry.author.split()[0] in known | {"Author", "Reviewer", "CI"}
        or plain.lower().endswith("bot")
        or (plain != entry.author and is_full_name(plain))
    )


NEW_LINE = re.compile(r"\n\s*")
# Entries run together on one line: after a sentence or a quote, or at a separator such as "||".
RUN_TOGETHER = re.compile(
    r"(?:(?<=[.?!\"”'’])\s*(?:[-–—•/;]\s)?|\s*\|+\s*|\s/\s|;\s)\s*(?=[A-Z]|\d{4}-\d{2})"
)


def split_entries(text: str, known: frozenset[str], boundary: re.Pattern[str]) -> list[Entry]:
    """Split text that holds several entries, at the boundaries where a new one clearly starts."""
    first = read_entry(BULLET.sub("", text), known)
    if first.author:
        known = known | {first.author.split()[0]}
    list_of_writers = bool(first.author and BULLET.match(text))
    starts, ends = [0], []
    for gap in boundary.finditer(text, len(text) - len(first.text)):
        following = text[gap.end() : gap.end() + 300]
        entry = read_entry(BULLET.sub("", following), known)
        is_next_writer = list_of_writers and entry.author and BULLET.match(following)
        if is_next_writer or starts_entry(entry, first, known):
            ends.append(gap.start())
            starts.append(gap.end())
    parts = [text[a:b].strip() for a, b in zip(starts, [*ends, None], strict=True)]
    return [read_entry(BULLET.sub("", part), known) for part in parts if re.search(r"\w", part)]


def read_entries(items: list[str], known: frozenset[str]) -> list[Entry]:
    """The entries in a field: one per item or per line, or run together on one line."""
    entries = []
    for item in items:
        found = split_entries(item, known, NEW_LINE)
        signed = len(found) == 1 and (found[0].author or len(items) == 1)
        entries += split_entries(item, known, RUN_TOGETHER) if signed else found
    return entries


# --- headings inside a long text ---

CONVERSATION = re.compile(
    r"^(?!related).*(?:comment|review.*convo|conversation|discussion|thread|repl(?:y|ies)|feedback|reviews)"
)
MIN_SPLIT = 1000  # characters; a shorter text is read whole anyway
MARKDOWN = re.compile(r"^\s*(?:#{1,6}\s+(.{1,80}?)|\*\*([^*]{1,80}?):?\*\*):?\s*$")
LABEL = re.compile(r"^([A-Z][^.!?:\n]{1,60}):\s*$")
LEAD_IN = re.compile(r"^([A-Z][\w/&()’' -]{1,45}):\s+(\S.*)$")
BARE = re.compile(r"^[A-Z][\w/&()’', -]{1,50}$")
MAX_HEADING_WORDS = 6
# A description flattened into one paragraph: "... in CI. Rollout plan: 1) ... Review thread: ...".
# Only known section names count there, since any "Word: ..." could be part of a sentence.
MIN_FLATTENED = 2000
MIN_LABELS = 3
SECTION_STARTS = """acceptance alternatives approach approvals background backout backwards?
    benchmarks? changed changelog changes checklist ci commits? compatibility conclusion
    context deliverables deployment design discussion docs documentation environment
    expected files follow-?ups? goals? high high-level impact implementation investigation
    key known linked links merge metrics migration monitoring motivation next non-goals
    notes observability observed open operational out performance post-merge problem
    proposal proposed references related release reviews? risks? rollback rollout root
    runbook safety scope security steps success summary telemetry testing tests? timeline
    trade-?offs? usage validation what why""".split()
FLAT_LABEL = re.compile(
    rf"(?:(?<=[.!?;)\"'\]`”’])(?<!\d\)) +|\n\s*)(?=[A-Z])"
    rf"((?i:{'|'.join(SECTION_STARTS)})\b[\w/&,'’ -]{{0,40}}(?: \([^()]{{1,60}}\))?):\s"
)


def read_heading(line: str, after_gap: bool) -> tuple[str | None, str] | None:
    """(heading, rest of the line), or None. `after_gap`: the line above is blank or absent."""
    if found := MARKDOWN.match(line):
        return (found.group(1) or found.group(2)), ""
    if re.match(r"\s*#{1,6} ", line):  # flattened: the section's text follows on the same line
        return None, line
    heading, rest = line.strip(), ""
    if found := LABEL.match(line):
        heading = found.group(1)
    elif after_gap and (found := LEAD_IN.match(line)):
        heading, rest = found.groups()
    elif not (after_gap and BARE.match(line)):
        return None
    is_cut_short = heading.count("(") > heading.count(")")  # "Validation (owner: Mei Lin)"
    if is_cut_short or len(outside_brackets(heading).split()) > MAX_HEADING_WORDS:
        return None
    return heading, rest


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """(heading, text) pairs. Text that has no heading of its own gets None."""
    if len(text) < MIN_SPLIT:
        return [(None, text)]
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    after_gap, in_code = True, False
    for line in text.split("\n"):
        heading, lines = sections[-1]
        in_code ^= line.lstrip().startswith("```")
        found = None if in_code else read_heading(line, after_gap)
        if found and found[0] and heading and CONVERSATION.search(heading.lower()):
            # "Update:" inside a comment that has its own header line, or the next speaker's name.
            is_label = not after_gap and not MARKDOWN.match(line)
            is_in_comment = is_label and any(map(is_header_line, lines))
            if is_in_comment or is_full_name(outside_brackets(split_head(found[0])[0])):
                found = None
        # A heading right under another heading has no text between them, so it stays text.
        if found and (heading is None or any(map(str.strip, lines))):
            sections.append((found[0], [found[1]]))
        else:
            lines.append(line)
        after_gap = not line.strip(" -=_*")
    joined = [(heading, "\n".join(lines).strip()) for heading, lines in sections]
    if any(heading and not body for heading, body in joined):  # a heading at the very end
        return split_flattened(None, text)
    return [part for heading, body in joined if body for part in split_flattened(heading, body)]


def split_flattened(heading: str | None, text: str) -> list[tuple[str | None, str]]:
    labels = list(FLAT_LABEL.finditer(text)) if len(text) >= MIN_FLATTENED else []
    labels = [m for m in labels if len(outside_brackets(m[1]).split()) <= MAX_HEADING_WORDS]
    if len(labels) < MIN_LABELS:
        return [(heading, text)]
    starts = [(heading, 0), *((m[1], m.end()) for m in labels)]
    ends = [*(m.start() for m in labels), len(text)]
    parts = [(name, text[a:b].strip()) for (name, a), b in zip(starts, ends, strict=True)]
    return parts if all(body for _, body in parts) else [(heading, text)]


# --- fields to blocks ---


def holds_comments(name: str, entries: list[Entry]) -> bool:
    """By name if the field is a conversation, else only if most entries have a writer and time."""
    if re.search(r"comments?$", name.lower()):
        return True
    signed = [e for e in entries if e.author]
    if CONVERSATION.search(name.lower()):
        return bool(entries and entries[0].author) and 2 * len(signed) >= len(entries)
    # "Intro call (Maya Chen)" in an activity log says who took part, not who wrote the entry.
    dated = [e for e in signed if e.at and is_name(outside_brackets(e.author or ""))]
    return len(dated) >= 2 and entries[0] in dated and 2 * len(dated) >= len(entries)


def comment_blocks(entries: list[Entry], headings: tuple[str, ...]) -> list[Block]:
    return [
        Block(kind="comment", text=e.text, headings=headings, author=e.author, at=e.at)
        for e in entries
    ]


def field_blocks(name: str, value: Any, known: frozenset[str]) -> Iterator[Block]:
    heading = field_heading(name)
    items = as_items(value)
    entries = read_entries(items, known)
    if holds_comments(name, entries):
        yield from comment_blocks(entries, (heading,))
        return
    text = "\n".join(items)
    for inner, part in split_sections(text) if len(items) == 1 else [(None, text)]:
        headings = (heading, inner) if inner else (heading,)
        if inner and CONVERSATION.search(inner.lower()):
            entries = read_entries([part], known)
            if len(entries) > 1 and holds_comments(inner, entries):
                yield from comment_blocks(entries, headings)
                continue
        yield Block(kind="section", text=part, headings=headings)


# --- metadata ---

# "na" is missing on purpose: in HubSpot it is the region North America.
NOBODY = frozenset({"", "tbd", "n/a", "none", "unassigned", "null", "-"})


def filled(record: Record, *names: str) -> dict[str, str]:
    return {k: v for k, v in pick(record, *names).items() if v.lower() not in NOBODY}


def parse_record(
    record: Record, path: str, *, source: Any, people: tuple[str, ...],
    status: str, labels: str, fields: tuple[str, ...],
) -> ParsedDocument:  # fmt: skip
    """What the four sources share. `people` names the fields to read, the author's first."""
    author = filled(record, people[0]).get(people[0])
    everyone = [p for p in unique(*(record.get(f) for f in people)) if p.lower() not in NOBODY]
    known = frozenset(name.split()[0] for name in everyone)
    return ParsedDocument(
        doc_id=record["dataset_doc_uuid"],
        source=source,
        title=one_line(record.get(record["title_field_name"])) or "",
        path=path,
        blocks=tuple(
            b for name in content_fields(record) for b in field_blocks(name, record[name], known)
        ),
        author=author,
        people=tuple(everyone),
        created_at=parse_time(record.get("created_at")),
        updated_at=parse_time(record.get("updated_at")),
        status=one_line(record.get(status)),
        labels=unique(record.get(labels)),
        fields=filled(record, *fields),
    )


def parse_jira(record: Record, path: str) -> ParsedDocument:
    return parse_record(
        record, path, source="jira", people=("reporter", "assignee"),
        status="status", labels="labels",
        fields=(
            "key", "issue_type", "priority", "severity", "components", "environment",
            "affected_regions", "affected_models", "customer_company", "customer_tier",
            "first_response_due_at", "sla_due_at", "resolution_date", "related_incident_id",
            "linked_issues", "related_github_prs", "related_confluence_pages",
        ),
    )  # fmt: skip


def parse_linear(record: Record, path: str) -> ParsedDocument:
    return parse_record(
        record, path, source="linear",
        people=("creator", "assignee", "reviewers"), status="status", labels="labels",
        fields=(
            "key", "project", "cycle", "priority", "estimate", "due_date", "release",
            "customer_impact", "security_review_required", "parent_issue", "sub_issues",
            "dependencies", "related_issues", "links", "related_links", "design_links",
            "linked_prs", "related_prs", "prs",
        ),
    )  # fmt: skip


def parse_github(record: Record, path: str) -> ParsedDocument:
    return parse_record(
        record, path, source="github",
        people=("author", "reviewers", "merged_by"), status="state", labels="labels",
        fields=(
            "pr_number", "base_branch", "head_branch", "merged_at", "merged_by", "merge_method",
            "ci_status", "breaking_change", "additions", "deletions", "files_changed_count",
            "linked_linear", "linked_jira", "related_prs",
        ),
    )  # fmt: skip


def parse_hubspot(record: Record, path: str) -> ParsedDocument:
    return parse_record(
        record, path, source="hubspot",
        people=("owner", "se_assigned", "csm_assigned"), status="stage", labels="use_cases",
        fields=(
            "company_id", "company_domain", "industry", "account_tier", "hq_region",
            "employee_count_range", "estimated_arr_range", "forecast_close_month",
            "last_activity_at", "next_step", "blockers", "interested_products",
            "deployment_requirements", "security_requirements", "competitors",
            "linked_support_tickets", "linked_gmail_threads", "linked_drive_docs",
            "linked_fireflies",
        ),
    )  # fmt: skip
