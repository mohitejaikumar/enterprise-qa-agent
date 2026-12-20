"""The shape every source is parsed into, and helpers shared by the nine parsers.

A parsed document is metadata plus an ordered list of blocks. A block is the smallest unit a
reader would point at: one Slack message, one email, one Jira comment, one page section.

Rules for every parser:
- Blocks hold only the record's content fields (`content_fields`), the text the benchmark
  searches. Everything else is metadata.
- No content is dropped or rewritten. `missing_words` checks this over the whole corpus.
- Metadata is named explicitly, never copied wholesale. Some records carry labels from building
  the benchmark (`original_location`, `dataset_noise_document`, `_meta`) that tell which documents
  were misfiled on purpose. No real company has those, so using them would be cheating.
- A record with an unexpected shape still parses, as fewer and larger blocks.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from enterprise_qa.schemas import Source

Record = dict[str, Any]
BlockKind = Literal["section", "message", "comment", "turn"]


class Block(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    text: str
    headings: tuple[str, ...] = ()  # outermost first, e.g. ("Rollback", "Step 2")
    author: str | None = None  # as written: "Priya (SRE)"
    at: str | None = None  # as written, because many are only "19:25 UTC"

    def render(self) -> str:
        """The block as a reader sees it, with author and time but without headings."""
        who = " ".join(p for p in (self.author, f"({self.at})" if self.at else None) if p)
        return f"{who}: {self.text}" if who else self.text


def render_blocks(blocks: Iterable[Block]) -> str:
    """Blocks as one text. A heading is printed once, where its section opens.

    The first block gets its full heading path, so a chunk cut from the middle of a page still
    says where it belongs: "Rollback", then "Step 2", then the text.
    """
    parts: list[str] = []
    open_headings: tuple[str, ...] = ()
    for block in blocks:
        shared = 0
        for ours, theirs in zip(open_headings, block.headings, strict=False):
            if ours != theirs:
                break
            shared += 1
        parts.append("\n".join([*block.headings[shared:], block.render()]))
        open_headings = block.headings
    return "\n\n".join(parts)


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: Source
    title: str
    path: str  # relative to generated_data/sources; stands in for a URL
    blocks: tuple[Block, ...]
    extra_blocks: tuple[Block, ...] = ()  # useful text the benchmark does not search
    author: str | None = None
    people: tuple[str, ...] = ()  # everyone named in metadata, author first, no repeats
    created_at: datetime | None = None
    updated_at: datetime | None = None
    status: str | None = None
    labels: tuple[str, ...] = ()
    fields: dict[str, str] = {}  # other metadata worth filtering on or showing, by name

    @property
    def container(self) -> str | None:
        """The folder the document is in: a Slack channel, mailbox, repo, space or Drive folder.

        Records also name their channel or space, but for documents misfiled on purpose that is
        the old place, so comparing the two would reveal which ones were moved.
        """
        return "/".join(self.path.split("/")[1:-1]) or None

    @property
    def text(self) -> str:
        return render_blocks(self.blocks)


Parser = Callable[[Record, str], ParsedDocument]  # (record, path)


def content_fields(record: Record) -> list[str]:
    """Names of the fields the benchmark searches, in order, skipping empty or absent ones."""
    return [name for name in record["content_field_names"] if record.get(name)]


def fix_newlines(text: str) -> str:
    r"""Turn literal backslash-n back into line breaks.

    Where the text has no real line break at all, every one is a broken line break. Where it has
    both, only a doubled one (a paragraph break) or one before a list item or heading is certain;
    the rest may be code such as printf("\n") and is left alone.
    """
    if "\\n" not in text:
        return text
    if "\n" not in text:
        # The whole text was escaped twice, so its quotes are broken in the same way.
        return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace('\\"', '"')
    text = re.sub(r"(?:\\r)?\\n(?:\\r)?\\n", "\n\n", text)
    return re.sub(r"\\n(?=\s*(?:[-*•] |\d+[.)] |#{1,6} ))", "\n", text)


def as_text(value: Any) -> str:
    """Any JSON value as readable text, with line breaks fixed."""
    if value is None:
        return ""
    if isinstance(value, str):
        return fix_newlines(value).strip()
    if isinstance(value, list):
        return "\n".join(t for t in map(as_text, value) if t)
    if isinstance(value, dict):
        return "\n".join(f"{k}: {t}" for k, v in value.items() if (t := as_text(v)))
    return json.dumps(value)


def as_items(value: Any) -> list[str]:
    """A list field as clean strings. A lone string counts as one item."""
    values = value if isinstance(value, list) else [value]
    return [t for t in map(as_text, values) if t]


def one_line(value: Any) -> str | None:
    return " ".join(as_text(value).split()) or None


def field_heading(name: str) -> str:
    """`acceptance_criteria` -> `Acceptance criteria`."""
    words = name.strip("_").replace("_", " ")
    return words[:1].upper() + words[1:]


def parse_time(value: Any) -> datetime | None:
    """ISO dates, ISO times and Unix seconds, as UTC. A time without a zone is taken as UTC."""
    text = one_line(value)
    if text is None:
        return None
    try:
        if re.fullmatch(r"\d{9,11}(\.\d+)?", text):
            return datetime.fromtimestamp(float(text), UTC)
        when = datetime.fromisoformat(text)
        return (when if when.tzinfo else when.replace(tzinfo=UTC)).astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def unique(*values: Any) -> tuple[str, ...]:
    """Flatten names or labels into one tuple, keeping order and dropping repeats."""
    return tuple(dict.fromkeys(item for value in values for item in as_items(value)))


def pick(record: Record, *names: str) -> dict[str, str]:
    """The named metadata fields that are filled, lists joined with commas."""
    picked = {name: ", ".join(as_items(record.get(name))) for name in names}
    return {name: " ".join(text.split()) for name, text in picked.items() if text}


def words(text: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", text.lower()))


def missing_words(record: Record, parsed: ParsedDocument) -> Counter[str]:
    """Words in the record's content fields that no block holds. Should be empty."""
    original = "\n".join(as_text(record[name]) for name in content_fields(record))
    return words(original) - words(parsed.text)
