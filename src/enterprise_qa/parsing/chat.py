"""Parsers for conversations: Slack threads, Gmail threads and Fireflies call transcripts.

Most threads are one string with a "speaker: text" line per message. The hard part is telling a
speaker from any other "Word: text" line (YAML, HTTP headers, "Note: ..."). A label counts as a
speaker when it matches someone in the participant list; without a match it needs other evidence
(`unlisted_speakers`). Text that cannot be split safely stays in the block before it.
"""

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence

from enterprise_qa.parsing.base import (
    Block,
    BlockKind,
    ParsedDocument,
    Record,
    as_items,
    as_text,
    content_fields,
    field_heading,
    one_line,
    parse_time,
    pick,
    unique,
)

# Content fields that describe the conversation instead of holding it.
NOTE_FIELD = re.compile(
    r"note|summ|topic|action|next_step|question|attach|header|link|referenc|recap|agenda|annotation"
    r"|closing|metadata|preview|tag|participant|attendee|uuid|location|title|comment",
    re.I,
)

NAME = r"[^\W\d_][^:\n\[\](){}<>|\"`=?!;]{0,45}?"
ROLE = r"\s?[(\[][^()\[\]\n]{1,50}[)\]]"
# Stray characters in front are common: " sam:", "\\sam:", "@sam:".
LABEL = re.compile(
    rf"[\s\\.@/]{{0,8}}[*_~>`]{{0,3}}(?P<name>{NAME})[?]{{0,2}}(?P<role>{ROLE})?[*_`]{{0,3}}:[*_]{{0,3}}"
)
DASH_ROLE = re.compile(r" [-–—|] |, ")  # "Tom Ellis - CTO", "Tom Ellis, CTO"
MENTION = re.compile(r"@([\w.\-]*\w)")
# A break that is not a line break ("\\n", "/n", a tab), in front of what may be a speaker.
BROKEN_BREAK = re.compile(
    rf"(?:\\[nrt]|/n|\t|<br ?/?>|\#newline)+\s*(?=[*_]{{0,2}}(?P<name>{NAME})(?:{ROLE})?:)"
)

# Parts of a handle that name a job, not a person: "ops-bot" must not make "ops: ..." a speaker.
JOBS = frozenset(
    "admin ae alert alerts api audit backend bench billing bot build ci client cloud comms"
    " compliance console cs csm customer data deploy design desk dev devex devops docs eng"
    " engineering eval exec finance frontend growth help hr incident infra integration it kernel"
    " launch lead legal manager marketing ml mlops model monitoring net network night on oncall ops"
    " pager partner partners partnerships people perf platform pm pmm procurement prod product qa"
    " release research routing runtime sales sdk se sec secops security seo service solutions sre"
    " staging status support system team tech travel ux vendor web workday".split()
)
# Last part of handles that are people or teams even when unlisted: "olivia_ops", "security-team".
TEAMS = frozenset(
    "admin bot cs csm eng finance infra lead legal oncall ops pm sales sec secops security sre"
    " support team".split()
)
# Words that often start a "Word: text" line inside a message and are never a speaker.
NOT_NAMES = frozenset(
    "a action actions actual after agenda all also artifacts ask assistant b baseline before"
    " blocker blockers body c code command commit contact context customer data date day done"
    " due error eta event events evidence example expected fallback file fix from goal goals"
    " host id idea impact input issue job key line link links log logs metadata metric metrics"
    " mode model name new next node note notes now observed old option order output owner owners"
    " p50 p95 p99 payload phase plan plus primary prompt q question reason ref release repro"
    " request response result results risk risks rollback root route run runtime scope secondary"
    " server service src stack stage state status step steps subject summary tag task temp test"
    " text then time timeline title to today todo tone trace type update url use user vendor"
    " version warn week".split()
)


OWNER_LIST = re.compile(
    r"\b(owners?|action items?|next steps|assignments|todos?|tasks|follow[- ]ups?|deliverables)"
    r"\s*(\([^)]*\))?\s*:[*_]*\s*$",
    re.I,
)


def bare(name: str) -> str:
    """A name without its role: "Priya N. (SRE)" -> "priya n."."""
    return re.split(r"\s?[(\[]", name.strip(), maxsplit=1)[0].lower()


def key(name: str) -> str:
    return re.sub(r"[\W_]", "", bare(name))


def name_parts(name: str) -> list[str]:
    """ "maria_support" -> ["maria", "support"]."""
    return [part for part in re.split(r"[\W_]+", bare(name)) if part]


def one_edit_apart(a: str, b: str) -> bool:
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    start = next((i for i, letter in enumerate(a) if letter != b[i]), len(a))
    return a[start:] == b[start + 1 :] or a[start + 1 :] == b[start + 1 :]


class Speakers:
    """The people in one conversation, found by the many ways a label can spell them."""

    def __init__(self, names: Iterable[str]) -> None:
        self.full: dict[str, str] = {}
        self.short: dict[str, str] = {}  # first name, last name, or the name without its role
        for name in names:
            self.full.setdefault(key(name), name)
            person = DASH_ROLE.split(name, maxsplit=1)[0]
            if person != name and key(person) and key(person) not in JOBS:
                self.short.setdefault(key(person), name)
            parts = name_parts(name)
            if len(parts) > 1 and not parts[-1].endswith("bot"):
                for part in (parts[0], parts[-1]):
                    if len(part) > 1 and part not in JOBS:
                        self.short.setdefault(part, name)
        self.full.pop("", None)

    def find(self, label: str) -> str | None:
        """The listed person a label refers to, if any."""
        if found := self.full.get(key(label)) or self.short.get(key(label)):
            return found
        parts = name_parts(label)
        if len(parts) == 2 and (found := self.full.get(parts[0]) or self.short.get(parts[0])):
            last = name_parts(found)[-1]  # "Jordan K" for "Jordan Kim", "sam-sre" for "sam"
            return found if last.startswith(parts[1]) or parts[1] in JOBS else None
        return None

    def misspelled(self, label: str) -> bool:
        """Threads are full of "nana: ..." for "ana" and "own: ..." for "owen"."""
        this = key(label)
        if len(this) < 2 or this in NOT_NAMES or name_parts(label)[0] in NOT_NAMES:
            return False
        return any(
            len(name) > 2 and one_edit_apart(this, name) for name in (*self.full, *self.short)
        )

    def add(self, label: str) -> None:
        self.full.setdefault(key(label), label.strip())


def label_at(line: str) -> tuple[re.Match[str], str] | None:
    """The "label:" that starts a line, and the text after it."""
    match = LABEL.match(line)
    return (match, line[match.end() :]) if match else None


def unlisted_speakers(text: str, speakers: Speakers) -> None:
    """Add labels that are speakers although the participant list lacks them."""
    nobody_listed = len(speakers.full) < 3
    mentioned = {key(name) for name in MENTION.findall(text)}
    candidates: Counter[str] = Counter()
    after_blank: Counter[str] = Counter()
    names: dict[str, re.Match[str]] = {}
    in_code = False
    lines = text.split("\n")
    for number, line in enumerate(lines):
        found = None if in_code or line[:2].isspace() else label_at(line)
        if line.count("```") % 2:
            in_code = not in_code
        if not found or not found[1].startswith((" ", "\t")) or not found[1].strip():
            continue
        match, rest = found
        this, parts = key(match["name"]), name_parts(match["name"])
        is_value = re.match(r"\s*(https?:|[{\[\"'\d])", rest) and not this.endswith("bot")
        if speakers.find(match["name"]) or is_value:
            continue
        if not parts or len(parts) > 4:
            continue
        one_word = " " not in match["name"].strip()
        is_word = this in NOT_NAMES or (
            parts[0] in NOT_NAMES and not (one_word and parts[0] == "customer")
        )
        if (
            (number == 0 and not is_word)  # a thread starts with a message
            or this.endswith("bot")
            or (one_word and this in mentioned and "." not in match["name"])
            or (one_word and len(parts) > 1 and not is_word and parts[-1] in TEAMS)
            or speakers.misspelled(match["name"])
        ):
            speakers.add(match["name"])
        elif not is_word:
            candidates[this] += 1
            after_blank[this] += one_word and not lines[number - 1].strip()
            names.setdefault(this, match)
    for this, count in candidates.items():
        if (count > 1 and (names[this]["role"] or nobody_listed)) or after_blank[this] > 2:
            speakers.add(names[this]["name"])


def message(kind: BlockKind, label: re.Match[str], text: str) -> Block:
    role = label["role"] or ""
    return Block(kind=kind, author=label["name"].strip() + role.rstrip(), text=text.strip())


def split_lines(text: str, speakers: Speakers, kind: BlockKind = "message") -> list[Block]:
    """Start a block at every line that begins with a speaker."""
    lines = text.split("\n")
    starts: dict[int, re.Match[str]] = {}
    after_blank = 0
    for number, line in enumerate(lines):
        match = LABEL.match(line)
        if not match:
            continue
        spaced = line[match.end() : match.end() + 1].strip() == ""
        if speakers.find(match["name"]) if spaced else key(match["name"]) in speakers.full:
            starts[number] = match
            after_blank += number == 0 or not lines[number - 1].strip()
    if after_blank > 0.8 * len(starts):
        starts = {n: m for n, m in starts.items() if not in_owner_list(lines, n)}

    blocks: list[Block] = []
    bounds = [*starts, len(lines)]
    if before := "\n".join(lines[: bounds[0]]).strip():
        blocks.append(Block(kind=kind, text=before))
    for start, end in zip(bounds, bounds[1:], strict=False):
        first = lines[start][starts[start].end() :]
        blocks.append(message(kind, starts[start], "\n".join([first, *lines[start + 1 : end]])))
    return blocks


def in_owner_list(lines: list[str], number: int) -> bool:
    """Whether "maria: draft the doc" is an item under "Owners:" instead of a new message.

    Only meaningful where messages are separated by blank lines.
    """
    while number > 0 and lines[number - 1].strip():
        number -= 1
        if OWNER_LIST.search(lines[number]):
            return True
    return False


def split_inline(text: str, speakers: Speakers) -> list[Block]:
    """Split a thread that runs on without line breaks: "maria: ready? sam: yes"."""
    names = sorted({bare(n) for n in speakers.full.values()} | set(speakers.short), key=len)
    if not names:
        return []
    any_name = "|".join(map(re.escape, reversed(names)))
    # "- maria: draft it" is an item in someone's list, unless blank lines separate the bullets.
    start = r"(?:(?<=\n\n)- |(?<![^\s;.])(?<!\s[-*•] )(?<![\s(]\d\) ))"
    label = re.compile(rf"{start}[*_]*(?P<name>{any_name})(?P<role>{ROLE})?[*_]*:\s", re.I)
    return cut(text, list(label.finditer(text)))


def split_without_colons(text: str, speakers: Speakers) -> list[Block]:
    """Split a thread whose lines start with a bare name: "maya Quick ping"."""
    names = sorted({bare(n) for n in speakers.full.values()}, key=len)
    if not names:
        return []
    any_name = "|".join(map(re.escape, reversed(names)))
    label = re.compile(rf"^[*_]*(?P<name>{any_name})(?P<role>{ROLE})?[*_]*(?=\s)", re.I | re.M)
    return cut(text, list(label.finditer(text)))


def cut(text: str, labels: Sequence[re.Match[str]]) -> list[Block]:
    """Blocks between labels. Nothing unless at least two people speak three times in total."""
    if len(labels) < 3 or len({key(m["name"]) for m in labels}) < 2 or text[: labels[0].start()]:
        return []
    ends = [*(m.start() for m in labels[1:]), len(text)]
    return [message("message", m, text[m.end() : end]) for m, end in zip(labels, ends, strict=True)]


def split_thread(text: str, speakers: Speakers) -> list[Block]:
    """One block per message, or a single block when no speaker can be found."""
    text = BROKEN_BREAK.sub(lambda m: "\n" if speakers.find(m["name"]) else m[0], text)
    unlisted_speakers(text, speakers)
    blocks = split_lines(text, speakers)
    if len(blocks) > 6:
        return blocks
    other = max(split_inline(text, speakers), split_without_colons(text, speakers), key=len)
    # With a few real line breaks, the rest must clearly run on before they are ignored.
    return other if len(other) > len(blocks) * (3 if len(blocks) > 3 else 1) else blocks


def section(name: str, value: object) -> list[Block]:
    """A field that is not part of the conversation, under its own name."""
    text = as_text(value)
    return [Block(kind="section", text=text, headings=(field_heading(name),))] if text else []


def document(record: Record, path: str, blocks: list[Block], **metadata: object) -> ParsedDocument:
    title = one_line(record.get(record["title_field_name"])) or ""
    return ParsedDocument.model_validate(
        {
            "doc_id": record["dataset_doc_uuid"],
            "source": path.split("/", 1)[0],
            "title": title,
            "path": path,
            "blocks": tuple(b for b in blocks if b.text),
            **metadata,
        }
    )


# Slack

THREAD_FIELD = re.compile(r"message|text|thread|content|body|conversation|transcript|log|raw|chat")


def slack_blocks(record: Record, speakers: Speakers) -> list[Block]:
    names = content_fields(record)
    # "content" is the thread, even when someone is called "jen_content".
    speaking = {
        name
        for name in names
        if key(name) in speakers.full or (speakers.find(name) and not THREAD_FIELD.search(name))
    }
    # A few threads have no shared field: each speaker's messages sit in a field named after them.
    per_speaker = len(names) > 1 and not any(
        THREAD_FIELD.search(name) for name in names if name not in speaking
    )
    blocks: list[Block] = []
    for name in names:
        value = record[name]
        if NOTE_FIELD.search(name) and name not in speaking:
            blocks += section(name, value)
        elif name in speaking or per_speaker:
            blocks += [Block(kind="message", author=name, text=t) for t in as_items(value)]
        else:
            blocks += [b for text in as_items(value) for b in split_thread(text, speakers)]
    return blocks


def parse_slack(record: Record, path: str) -> ParsedDocument:
    participants = as_items(record.get("participants") or [])
    speakers = Speakers(participants)
    blocks = slack_blocks(record, speakers)
    starter = next((b.author for b in blocks if b.author), None)
    author = (speakers.find(starter) or starter) if starter else None
    return document(
        record,
        path,
        blocks,
        author=author,
        people=unique(author, participants),
        created_at=parse_time(record.get("first_message_ts")),
        updated_at=parse_time(record.get("last_message_ts")),
        fields=pick(record, "thread_ts"),
    )


# Gmail

HEADER = re.compile(r"^\s*(From|To|Cc|Bcc|Date|Sent|Subject|Reply-To|Attachments?)\s*:(.*)$", re.I)
QUOTED = re.compile(r"forward|original|quoted|wrote:?\s*$|^\s*>", re.I)
# "On Thu, 11 Jun 2026 at 08:39 AM, Jonas Weber <jonas@x.ai> wrote:"
WROTE = re.compile(
    r"^On (?P<at>.*\d\)?(?: ?[AP]M)?(?: \(?(?:UTC|GMT|BST|IST|JST|CES?T|[PMCE][SD]?T)\)?)?),?\s+"
    r"(?P<name>[^\d<>]+(?:<[^>]*>)?|[^\s<>]+@\S+)\s+wrote:\s*$",
    re.I,
)
# A line that only separates emails: "---", "--- Message 2/5 ---", "-----Original Message-----".
MARKER = re.compile(r"^\W*((original|forwarded) )?(message|email)?\W*\d*\W*(of)?\W*\d*\W*$", re.I)


def header_at(lines: list[str], start: int) -> dict[str, str]:
    """The run of header lines at `start`, by lower-case name."""
    headers: dict[str, str] = {}
    for line in lines[start:]:
        match = HEADER.match(line)
        if not match:
            break
        headers.setdefault(match[1].lower(), match[2].strip())
    return headers


def email_starts(text: str, quoted: bool) -> list[int]:
    """Lines where an email starts, with or without the emails quoted inside others."""
    lines = text.split("\n")
    starts = []
    for number, line in enumerate(lines):
        if not HEADER.match(line) or (number and HEADER.match(lines[number - 1])):
            continue
        headers = header_at(lines, number)
        if "from" not in headers or len(headers) < 2:
            continue
        above = next((i for i in range(number - 1, -1, -1) if lines[i].strip()), None)
        if above is not None and QUOTED.search(lines[above]) and not quoted:
            continue
        has_marker = above is not None and MARKER.match(lines[above])
        starts.append(above if has_marker and above is not None else number)
    return starts


def wrote_starts(text: str) -> list[int]:
    """Lines such as "On Thu, 11 Jun 2026 at 08:39, Jonas Weber wrote:"."""
    return [number for number, line in enumerate(text.split("\n")) if WROTE.match(line)]


def split_emails(text: str, expected: int) -> list[str]:
    """Split one string holding a thread. Quoted emails count as separate ones only where the
    record promises more messages than there are without them."""
    starts = email_starts(text, quoted=False)
    lines = text.split("\n")
    if len(starts) < expected:
        wrote = wrote_starts(text)
        # "... wrote:" may be followed by the same email's "From:" line.
        behind = {
            n for w in wrote for n in (w + 1, w + 2) if "".join(lines[w + 1 : n]).strip() == ""
        }
        behind = {n for n in behind if n < len(lines) and HEADER.match(lines[n])}
        every = email_starts(text, quoted=True)
        options = [starts, every]
        options += [sorted({*wrote, *(n for n in found if n not in behind)}) for found in options]
        starts = max((o for o in options if len(o) <= expected), key=len)
    bounds = sorted({0, *starts, len(lines)})
    parts = ["\n".join(lines[a:b]).strip() for a, b in zip(bounds, bounds[1:], strict=False)]
    return [p for p in parts if p]


def email_block(text: str, author: str | None = None, at: str | None = None) -> Block:
    """One email. From and Date move to the block's author and time, the rest stays as text."""
    lines = text.replace("\r\n", "\n").split("\n")
    if wrote := WROTE.match(lines[0]):
        author, at = wrote["name"].strip(), wrote["at"]
        lines = "\n".join(lines[1:]).strip().split("\n")
    start = next((i for i, line in enumerate(lines[:6]) if HEADER.match(line)), None)
    if start is None or any(len(line) > 80 for line in lines[:start]):
        return Block(
            kind="message" if author else "section", author=author, at=at, text="\n".join(lines)
        )
    headers = header_at(lines, start)
    end = start + next(
        (i for i, line in enumerate(lines[start:]) if not HEADER.match(line)), len(lines)
    )
    sender = headers.get("from")
    if not sender and start and "@" in lines[start - 1]:  # the first line lost its "From:"
        sender = lines.pop(start - 1).strip()
        start, end = start - 1, end - 1
    when = headers.get("date") or headers.get("sent")
    repeated = [wrote[0]] if wrote and (sender or when) else []  # keep what the headers replace
    moved = {value for value in (headers.get("from"), when) if value}
    kept = [line for line in lines[start:end] if not is_moved(line, moved)]
    return Block(
        kind="message",
        author=sender or author,
        at=when or at,
        text="\n".join([*repeated, *lines[:start], *kept, *lines[end:]]).strip(),
    )


def is_moved(header: str, moved: set[str]) -> bool:
    """Whether a header line is the one that became the author or the time. A second, different
    "From:" line stays in the text."""
    match = HEADER.match(header)
    return bool(
        match and match[1].lower() in ("from", "date", "sent") and match[2].strip() in moved
    )


def unpack_json(text: str) -> object:
    """The list inside a string such as '["From: ...", ...]', or the string itself."""
    if text[:1] not in ("[", "{"):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def gmail_blocks(record: Record) -> list[Block]:
    expected = int(count) if (count := str(record.get("message_count"))).isdigit() else 0
    blocks: list[Block] = []
    for name in content_fields(record):
        value = record[name]
        if isinstance(value, str):
            value = unpack_json(value)
        items = as_items(value)
        if any(HEADER.match(item) and "\n" not in item for item in items):  # one item per line
            items = [value := "\n".join(items)]
        if len(items) < expected:
            split = [part for item in items for part in split_emails(item, expected)]
            items = split if isinstance(value, str) or len(split) == expected else items
        if NOTE_FIELD.search(name) and not any(email_starts(t, quoted=True) for t in items):
            blocks += section(name, value)
            continue
        # Some threads keep the headers apart: "message_2_body" with "message_2_from", or
        # "messages" with a list "messages_from".
        prefix = re.sub(r"_(body|text|raw|content)$", "", name)
        senders, dates = (as_items(record.get(f"{prefix}_{part}")) for part in ("from", "date"))
        aligned = len(senders) == len(dates) == len(items)
        for number, item in enumerate(items):
            author, at = (senders[number], dates[number]) if aligned else (None, None)
            blocks.append(email_block(item, author, at))
    return blocks


def parse_gmail(record: Record, path: str) -> ParsedDocument:
    blocks = gmail_blocks(record)
    author = next((b.author for b in blocks if b.author), None)
    return document(
        record,
        path,
        blocks,
        author=author,
        people=unique(
            author, record.get("participants_internal"), record.get("participants_external")
        ),
        created_at=parse_time(record.get("first_email_at")),
        updated_at=parse_time(record.get("last_email_at")),
        fields=pick(
            record,
            "thread_id",
            "thread_type",
            "related_account",
            "deal_id",
            "region",
            "message_count",
            "attachments",
            "related_links",
        ),
    )


# Fireflies

CLOCK = r"S?\d{0,2}:\d{2}(?::\d{2})?(?:\.\d+)?"
# Some turns have two times: "[10:22] [00:11:00] Samir: ..." or "02:48 03:00 Priya: ...".
TURN_TIME = re.compile(
    rf"^\s*(?:-+\s)?\\?[(\[]?(?P<at>{CLOCK}(?:\s*[-–]\s*{CLOCK})?)\\?[)\]]?"
    rf"(?:\s*\[(?P<second>{CLOCK})\]|\s+(?P<bare>{CLOCK})(?=\s+[^\W\d_][^:\[\]]{{0,60}}:\s))?"
    r"\s*(?:[-–—|]\s*)?"
)
TURN_NAME = re.compile(rf"\[?(?P<name>{NAME})\]?(?P<role>\s?\([^()\n]{{1,60}}\))?\s*:(?:\s+|$)")
REMARK = re.compile(r"[\[(][^\[\]()\n]{1,60}[\])]\s+")  # "[00:12] (crosstalk) Samir: yes"
NAME_THEN_TIME = re.compile(rf"^(?P<name>{NAME})\s*[(\[](?P<at>{CLOCK})[)\]]\s*:?\s*")
BROKEN_TURN = re.compile(rf"(?:\\[nr])+\s*(?=\\?[(\[]?{CLOCK})")
DIVIDER = re.compile(r"^\s*[-=*—]{2,}\s*(?P<title>.*?)\s*[-=*—]*\s*$")


def is_person(name: str, speakers: Speakers) -> bool:
    """Whether the label after a time is a speaker and not "Next steps:"."""
    # "Speaker 2 - Ana", "Ana - Acme"
    if any(speakers.find(part) for part in (name, *DASH_ROLE.split(name))):
        return True
    words = name.split()
    if name.isupper() and len(words) > 1:  # "[06:00] HIRING AND PEOPLE:"
        return False
    if re.fullmatch(r"(speaker|participant|unknown|caller)\W*\w*", name.strip(), re.I):
        return True
    return len(words) <= 4 and key(name) not in NOT_NAMES and all(w[:1].isupper() for w in words)


def turn_at(line: str, speakers: Speakers) -> Block | None:
    """The turn that a line starts: "[00:12] Maya (SE): hi", or "Maya: hi" for a known person."""
    if match := NAME_THEN_TIME.match(line):
        if speakers.find(match["name"]):
            return Block(
                kind="turn", author=match["name"], at=match["at"], text=line[match.end() :]
            )
    time = TURN_TIME.match(line)
    at, rest = None, line
    if time:
        at = ", ".join(dict.fromkeys(t for t in time.group("at", "second", "bare") if t))
        rest = line[time.end() :]
    name = TURN_NAME.match(rest)
    if name and (is_person(name["name"], speakers) if at else speakers.find(name["name"])):
        author = name["name"].strip() + (name["role"] or "")
        return Block(kind="turn", author=author, at=at, text=rest[name.end() :])
    if at and (remark := REMARK.match(rest)):
        name = TURN_NAME.match(rest, remark.end())
        if name and speakers.find(name["name"]):
            author = name["name"].strip() + (name["role"] or "")
            return Block(kind="turn", author=author, at=at, text=remark[0] + rest[name.end() :])
    return Block(kind="turn", at=at, text=rest) if at else None


def split_transcript(text: str, speakers: Speakers) -> list[Block]:
    """Text before the first turn, the turns, and what follows the last one."""
    text = BROKEN_TURN.sub("\n", text)
    blocks = [Block(kind="section", text="")]
    body: list[str] = []
    title: str | None = None  # a "--- Pricing ---" line, waiting for the turn it introduces

    def close() -> None:
        blocks[-1] = blocks[-1].model_copy(
            update={"text": "\n".join([blocks[-1].text, *body]).strip()}
        )
        body.clear()

    for line in text.split("\n"):
        if turn := turn_at(line, speakers):
            close()
            blocks.append(turn.model_copy(update={"headings": (title,) if title else ()}))
            title = None
        elif len(blocks) > 1 and (divider := DIVIDER.match(line)):
            if title:
                body.append(title)
            title = divider["title"] or None
        else:
            if title:
                body.append(title)
                title = None
            body.append(line)
    if title:
        body.append(title)
    after = closing_lines(body) if len(blocks) > 1 else []
    del body[len(body) - len(after) :]
    close()
    return [*blocks, Block(kind="section", text="\n".join(after).strip())]


def closing_lines(body: list[str]) -> list[str]:
    """Lines after the last turn that are notes about the call, not more of what was said."""
    for number, line in enumerate(body):
        if line.strip() and not re.match(r"\s*([-*•]|\d+[.)])\s", line):
            return body[number:]
    return []


def fireflies_blocks(record: Record, speakers: Speakers) -> list[Block]:
    blocks: list[Block] = []
    for name in content_fields(record):
        if NOTE_FIELD.search(name):
            blocks += section(name, record[name])
            continue
        items = as_items(record[name])
        turns = [b for item in items for b in split_transcript(item, speakers) if b.text]
        if sum(b.kind == "turn" for b in turns) >= 3:
            blocks += turns
        else:
            blocks += section(name, record[name])
    return blocks


def parse_fireflies(record: Record, path: str) -> ParsedDocument:
    owner = one_line(record.get("redwood_owner"))
    people = unique(owner, record.get("redwood_attendees"), record.get("customer_attendees"))
    return document(
        record,
        path,
        fireflies_blocks(record, Speakers(people)),
        author=owner,
        people=people,
        created_at=parse_time(record.get("recorded_at")),
        fields=pick(
            record,
            "customer_company",
            "meeting_id",
            "call_type",
            "duration_minutes",
            "crm_deal_id",
            "competitors_mentioned",
            "transcription_quality",
        ),
    )
