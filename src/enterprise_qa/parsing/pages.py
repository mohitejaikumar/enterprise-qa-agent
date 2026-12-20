"""Parsers for the two page-like sources, Confluence and Google Drive: one block per section.

Almost every page is plain text, and each one marks its sections in its own way. So we first find
the style a page uses and then split on that style only. Lines in a weaker style (a "Example:"
label inside a section, a numbered step) stay in the text of their section.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import PurePosixPath
from textwrap import dedent
from typing import Literal

from enterprise_qa.parsing.base import (
    Block,
    ParsedDocument,
    Record,
    as_text,
    content_fields,
    field_heading,
    one_line,
    parse_time,
    pick,
    unique,
)

Style = Literal["marked", "banner", "underlined", "bare", "numbered", "colon"]

MAX_HEADING = 120  # characters
LONG_SECTION = 2_000  # characters
FIRST_NUMBERS = (0, 1, ord("A"))

MARKED = re.compile(r"(?P<hashes>#{1,6})\s+(?P<md>\S.*)|h(?P<wiki>[1-6])\.\s+(?P<wiki_text>\S.*)")
FENCE = re.compile(r"```|~~~|\{(?:code|noformat)\b[^}]*\}")
UNDERLINE = re.compile(r"={3,}|-{3,}")
# "=== Meeting notes ===" or "-- Highlights --", but not "--- begin snippet ---"
BANNER = re.compile(r"(?:={2,}|-{2,}) (?!.*\b(?i:begin|end|snip|snippet)\b)(?P<text>\w.*?)[ =-]*")
BOLD = re.compile(r"\*\*(?P<text>[^*]+)\*\*:?")
# "2) Rollback", "2.1 Rollback", "B. Contacts", "Phase 2: Rollout", "Slide 3 - Pricing"
NUMBERED = re.compile(
    r"(?:(?P<word>Phase|Step|Slide|Section|Part|Stage|Scenario|Week|Day|Experiment|Option|Template|"
    r"Example|Issue|Objective|Objection|Tab|Incident|Case|Module|Milestone) )?"
    r"(?P<number>\d{1,2}(?:\.\d{1,2})*|[A-Z]\d{0,2})(?(word)\b|(?P<mark>[.)]|(?<=\.\d)) ).*\w.*"
)
# "Appendix: log queries" is a heading, "Owner: Maya" is not.
LABELLED_HEADING = re.compile(
    r"(?i)(appendix|annex|runbook|playbook|template|example|table|sheet|tab|checklist|procedure|"
    r"quick ?start|quick reference|\w+ (runbook|playbook|checklist|example|matrix|table|template))"
    r"\b[^:]{0,15}: "
)
LIST_OR_TABLE = re.compile(r"[-*•|]|\d+[.)]\s|={3,}")
CODE_CHARACTERS = re.compile(r"[{}<>=;$\\`|]|\w,\w|\w\(|_\w+_|\S {3,}\S")
# "Use the matrix below to decide:" introduces what follows; it does not name a section.
SENTENCE = re.compile(
    r"(?i)(we|you|it|if|this(?! (week|month|quarter|sprint))|these|they|there|here|then|for each|"
    r"for all|use the|run the) "
    r"|.*\b(following|below|must|should|(?<!to )includes?|are|is|by|with|via|that|when|for|to|of)"
    r"\s*:$"
)
# " (flat 1-5 scale; required)" is ignored when judging whether a line is a heading.
ASIDE = re.compile(r" \([^)]*\)")
# "2026-02-23 (Day 4)" is an entry of the section above it if that is a "Timeline" or "Daily notes".
DATED = re.compile(r"\d{4}-\d{2}-\d{2}\b")
LOG = re.compile(
    r"(?i).*(\b(log|playlog|timeline|diary|journal|history|entries|daily|day-by-day)\b"
    r"|chronolog|\bnotes$)"
)
# Sections that close a page. They stand on their own even where the page changes heading style.
CLOSING = re.compile(
    r"(?i)(appendix|open questions|unresolved|next steps|action items|to-?dos?|notes|references|"
    r"related|links|contacts?|owner|change ?log|"
    r"(change|revision|version|document) (log|history|maintenance))"
)


@dataclass(frozen=True)
class Heading:
    line: int  # first line of the heading, counting a rule above it
    body: int  # first line after the heading and its underline
    text: str
    style: Style
    level: int = 1
    series: str = ""  # numbered headings that count together, such as "Phase" or ")"
    number: str = ""


def code_lines(lines: list[str]) -> set[int]:
    """Lines inside fenced code blocks, fences included. An unclosed fence is ignored."""
    fences = [i for i, line in enumerate(lines) if len(FENCE.findall(line)) % 2]
    pairs = zip(fences[::2], fences[1::2], strict=False)
    return {i for start, end in pairs for i in range(start, end + 1)}


def marked_heading(i: int, line: str) -> Heading | None:
    match = MARKED.fullmatch(line.strip())
    if not match:
        return None
    if match["wiki"]:
        return Heading(i, i + 1, match["wiki_text"], "marked", int(match["wiki"]))
    return Heading(i, i + 1, match["md"].rstrip("# "), "marked", len(match["hashes"]))


def looks_like_label(line: str) -> bool:
    """Whether a line ending in a colon names a section: "Rollback plan:"."""
    core = ASIDE.sub("", line).replace("->", "")
    if line[0].islower() and " " not in line:  # "labels:" in YAML
        return False
    if ": " in core and not LABELLED_HEADING.match(core):  # a key and a value
        return False
    return not SENTENCE.match(core) and not re.search(r"[{}<>=;|]|\w\((?!e?s\))", core)


def looks_like_title(line: str, following: str) -> bool:
    """Whether a line standing after a blank line, without a closing colon, names a section."""
    if not line[0].isalnum() and line[0] not in "\"'“":
        return False
    core = ASIDE.sub("", line).replace("->", "")
    if line[0].islower() or line[-1] in ".,;!?" or CODE_CHARACTERS.search(core):
        return False
    if ": " in core and not LABELLED_HEADING.match(core):
        return bool(LIST_OR_TABLE.match(following)) and not line.startswith(("Note", "Owner"))
    return True


def plain_heading(i: int, line: str, following: str) -> Heading | None:
    """A heading without markup, judged by the line and the one after it."""
    line = line.rstrip()
    if not line or line[0].isspace() or len(line) > MAX_HEADING:
        return None
    if banner := BANNER.fullmatch(line):
        return Heading(i, i + 1, banner["text"].rstrip(": "), "banner")
    if bold := BOLD.fullmatch(line):
        line = bold["text"].strip()
    underlined = bool(UNDERLINE.fullmatch(following)) and "|" not in line
    body = i + 2 if underlined else i + 1
    text = line.rstrip(": ")
    if numbered := NUMBERED.fullmatch(line):
        if line[-1] in ".,;!":
            return None
        kind = "A" if numbered["number"][0].isalpha() else "1"
        series = (numbered["word"] or "") + kind + (numbered["mark"] or "")
        style: Style = "underlined" if underlined else "numbered"
        return Heading(i, body, text, style, 1, series, numbered["number"])
    if line[0] in "-*•|>#" or not re.search(r"[^\W\d_]{2}", line):
        return None
    if underlined:
        return Heading(i, body, text, "underlined")
    if line.endswith(":"):
        return Heading(i, body, text, "colon") if looks_like_label(line) else None
    return Heading(i, body, text, "bare") if looks_like_title(line, following) else None


def plain_headings(lines: list[str], code: set[int]) -> list[Heading]:
    found = []
    for i, line in enumerate(lines):
        if i in code or not starts_paragraph(lines, i):
            continue
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if heading := plain_heading(i, line, following):
            found.append(heading)
    return found


def starts_paragraph(lines: list[str], i: int) -> bool:
    """Whether a blank line, or a "-----" rule standing alone, comes before line i."""
    if i == 0 or not lines[i - 1].strip():
        return True
    return bool(UNDERLINE.fullmatch(lines[i - 1].strip())) and starts_paragraph(lines, i - 1)


def tight_headings(lines: list[str], code: set[int]) -> list[Heading]:
    """Headings of a page that puts no blank lines between its sections: "Purpose:", "Audience:"."""
    found = []
    for i, line in enumerate(lines[:-1]):
        heading = None if i in code else plain_heading(i, line, lines[i + 1].strip())
        if heading and heading.style == "colon":
            found.append(heading)
    return drop_empty(found, lines) if len(found) >= 3 else []


def main_series(headings: list[Heading], lines: list[str]) -> list[Heading]:
    """The numbered headings that run through the page as its main sections, or nothing.

    They count upwards and cover much of the page. Steps inside one section do not: they cover
    little, or directly follow the heading they belong to.
    """
    for members in by_series(headings):
        series = counting_up(members)
        if len(series) < 3 or number_key(series[0])[-1] not in FIRST_NUMBERS:
            continue
        covers_page = series[-1].line - series[0].line >= len(lines) * 0.4
        above = [h for h in headings if h.line < series[0].line and not h.series]
        is_list = len(above) > 1 and is_empty(above[-1], series[0], lines)
        if covers_page and not is_list:
            return [replace(h, level=h.number.count(".") + 1) for h in series]
    return []


def by_series(headings: list[Heading]) -> list[list[Heading]]:
    series: dict[str, list[Heading]] = {}
    for heading in headings:
        if heading.series:
            series.setdefault(heading.series, []).append(heading)
    return list(series.values())


def counting_up(members: list[Heading]) -> list[Heading]:
    """Members in rising order, skipping lists that start again at 1 inside a section.

    Nothing if it is unclear whether a number goes on with the outer count or the inner one.
    """
    kept = members[:1]
    for before, heading in pairwise(members):
        if number_key(heading) <= number_key(kept[-1]):
            continue
        if before is not kept[-1] and number_key(heading)[-1] == number_key(before)[-1] + 1:
            return []
        kept.append(heading)
    return kept


def number_key(heading: Heading) -> list[int]:
    return [int(n) if n.isdigit() else ord(n) for n in re.findall(r"\d+|[A-Z]", heading.number)]


def same_count(a: Heading, b: Heading) -> bool:
    """Whether two headings are steps of one count: 2) and 3), but not A) and A1). Or two dates."""
    if DATED.match(a.text) and DATED.match(b.text):
        return True
    same_depth = len(number_key(a)) == len(number_key(b))
    return bool(a.series) and a.series == b.series and same_depth


def is_empty(heading: Heading, following: Heading, lines: list[str]) -> bool:
    return not any(line.strip() for line in lines[heading.body : following.line])


def choose(headings: list[Heading], lines: list[str]) -> list[Heading]:
    """Keep the headings in the style the page uses for its main sections."""
    unnumbered = [h for h in headings if not h.series]
    if series := main_series(headings, lines):
        first, last = series[0].line, series[-1].line
        inside = Counter(h.style for h in unnumbered if first < h.line < last)
        after = Counter(h.style for h in unnumbered if h.line > last)

        def is_section(h: Heading) -> bool:
            """Not a label inside a numbered section, the last one included."""
            own_style = inside[h.style] < after[h.style] or bool(CLOSING.match(h.text))
            return h.line < first or (h.line > last and own_style)

        return in_order(series + [h for h in unnumbered if is_section(h)])

    banners = [h for h in headings if h.style == "banner"]
    if len(banners) >= 3 and len(banners) * 2 >= len(unnumbered):
        return banners

    underlined = [h for h in headings if h.style == "underlined"]
    titles = in_order(underlined + [h for h in headings if h.style == "bare"])
    if len(underlined) >= 3 and len(underlined) * 2 >= len(titles):
        return underlined

    uses = Counter(h.text for h in unnumbered)
    labels = [h for h in unnumbered if h.style == "colon" and uses[h.text] == 1]
    if titles and len(titles) >= len(labels):
        # Labels between titles belong to the title above them.
        first, last = titles[0].line, titles[-1].line
        labels = [h for h in labels if h.line < first or (h.line > last and CLOSING.match(h.text))]
    return in_order(titles + labels)


def nest_log_entries(headings: list[Heading]) -> list[Heading]:
    """Put dated headings one level below the log or timeline they belong to."""
    nested = []
    in_log = False
    for heading in headings:
        dated = bool(DATED.match(heading.text))
        if not dated:
            in_log = bool(LOG.match(ASIDE.sub("", heading.text)))
        nested.append(replace(heading, level=2) if dated and in_log else heading)
    return nested


def in_order(headings: list[Heading]) -> list[Heading]:
    return sorted(headings, key=lambda h: h.line)


def find_headings(lines: list[str]) -> list[Heading]:
    code = code_lines(lines)
    marked = [h for i, x in enumerate(lines) if i not in code and (h := marked_heading(i, x))]
    wiki = [h for h in marked if lines[h.line].lstrip()[0] == "h"]
    if len(wiki) >= 2:
        return wiki  # in wiki markup "# " is a numbered list item
    plain = plain_headings(lines, code)
    if len({h.text for h in marked if h.level > 1}) >= 2:
        return marked
    # With "# " alone the line may also be a comment in unfenced code.
    top = [h for h in marked if h.text[0].isupper() and (h.line == 0 or not lines[h.line - 1])]
    if len(top) >= 3 and len(top) >= sum(not h.series for h in plain):
        return top
    chosen = drop_empty(nest_log_entries(choose(plain, lines)), lines)
    if len(chosen) < 2 and sum(map(len, lines)) > LONG_SECTION:
        return tight_headings(lines, code) or chosen
    return chosen


def drop_empty(headings: list[Heading], lines: list[str]) -> list[Heading]:
    """Settle plain headings that have no text of their own.

    One such heading is the parent of the next, and of the steps 2), 3) if the next is 1). Several
    in a row, or one at the very end ("End of document"), are ordinary lines.
    """
    end = Heading(len(lines), len(lines), "", "bare")
    empty = {h.line for h, following in pairwise([*headings, end]) if is_empty(h, following, lines)}
    kept: list[Heading] = []
    child: Heading | None = None
    for heading, following in pairwise([*headings, end]):
        if heading.line in empty and (following is end or following.line in empty):
            continue
        above = kept[-1] if kept else None
        if (
            above
            and above.line in empty
            and above.level >= heading.level
            and not same_count(above, heading)
        ):
            heading = child = replace(heading, level=above.level + 1)
        elif child and same_count(child, heading):
            heading = replace(heading, level=child.level)
        else:
            child = None
        kept.append(heading)
    return kept


def numbered_parts(lines: list[str]) -> list[Heading]:
    """The titled parts of a long section: numbered 1, 2, 3 with text under each, or nothing."""
    for parts in by_series(plain_headings(lines, code_lines(lines))):
        keys = [number_key(h) for h in parts]
        rising = all(a[:-1] == b[:-1] and a[-1] + 1 == b[-1] for a, b in pairwise(keys))
        end = Heading(len(lines), len(lines), "", "bare")
        titled = not any(is_empty(a, b, lines) for a, b in pairwise([*parts, end]))
        if len(parts) >= 2 and keys[0][-1] in FIRST_NUMBERS and rising and titled:
            return parts
    return []


def split_at(lines: list[str], headings: list[Heading]) -> tuple[str, list[str]]:
    """The text before the first heading, and the text under each heading."""
    ends = [h.line for h in headings] + [len(lines)]
    bodies = [tidy(lines[h.body : end]) for h, end in zip(headings, ends[1:], strict=True)]
    return tidy(lines[: ends[0]]), bodies


def tidy(lines: list[str]) -> str:
    """Join lines without the blank lines around them or a closing "-----" rule."""
    end = len(lines)
    while end and (not lines[end - 1].strip() or UNDERLINE.fullmatch(lines[end - 1].strip())):
        end -= 1
    return "\n".join(lines[:end]).strip("\n").rstrip()


def split_sections(text: str, parents: tuple[str, ...] = ()) -> list[Block]:
    """One block per section, and one per numbered part where a section is long."""
    first, _, rest = text.partition("\n")
    lines = [first, *dedent(rest).split("\n")]  # some pages are indented as a whole
    headings = find_headings(lines)
    intro, bodies = split_at(lines, headings)
    blocks = section_blocks(intro, parents) if intro else []
    path: list[Heading] = []
    for heading, body in zip(headings, bodies, strict=True):
        path = [h for h in path if h.level < heading.level] + [heading]
        blocks += section_blocks(body, (*parents, *(h.text for h in path)))
    return blocks


def section_blocks(text: str, path: tuple[str, ...]) -> list[Block]:
    lines = text.split("\n")
    parts = numbered_parts(lines) if len(text) > LONG_SECTION else []
    if not parts:
        return [Block(kind="section", text=text, headings=path)]
    intro, bodies = split_at(lines, parts)
    blocks = [Block(kind="section", text=intro, headings=path)] if intro or path else []
    for part, body in zip(parts, bodies, strict=True):
        blocks.append(Block(kind="section", text=body, headings=(*path, part.text)))
    return blocks


def field_blocks(name: str, value: object) -> list[Block]:
    """The blocks of one of several content fields, under a heading made from the field's name."""
    top = field_heading(name)
    if not isinstance(value, str):
        return [Block(kind="section", text=as_text(value), headings=(top,))]
    blocks = split_sections(as_text(value), (top,))
    first = blocks[0].headings
    if len(first) > 1 and first[1].lower() == top.lower():  # the text repeats the field's name
        return [blocks[0].model_copy(update={"headings": first[1:]}), *blocks[1:]]
    return blocks


def page_blocks(record: Record) -> tuple[Block, ...]:
    names = [name for name in content_fields(record) if as_text(record[name])]
    if len(names) == 1:
        blocks = split_sections(as_text(record[names[0]]))
    else:
        blocks = [block for name in names for block in field_blocks(name, record[name])]
    # A heading without text of its own lives on in the heading path of the blocks below it.
    return tuple(block for block in blocks if block.text)


def page_title(record: Record, path: str) -> str:
    return one_line(record.get(record["title_field_name"])) or PurePosixPath(path).stem


def parse_confluence(record: Record, path: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id=record["dataset_doc_uuid"],
        source="confluence",
        title=page_title(record, path),
        path=path,
        blocks=page_blocks(record),
        author=one_line(record.get("author")),
        people=unique(record.get("author"), record.get("reviewers")),
        created_at=parse_time(record.get("created_at")),
        updated_at=parse_time(record.get("last_updated")),
        status=one_line(record.get("status")),
        labels=unique(record.get("labels")),
        fields=pick(record, "owner_team", "confidentiality", "related_pages"),
    )


def parse_google_drive(record: Record, path: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id=record["dataset_doc_uuid"],
        source="google_drive",
        title=page_title(record, path),
        path=path,
        blocks=page_blocks(record),
        author=one_line(record.get("owner")),
        people=unique(record.get("owner"), record.get("collaborators")),
        created_at=parse_time(record.get("created_at")),
        updated_at=parse_time(record.get("last_modified")),
        status=one_line(record.get("status")),
        labels=unique(record.get("tags")),
        fields=pick(record, "team", "doc_type", "linked_artifacts"),
    )
