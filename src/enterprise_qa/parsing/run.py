"""Parse the corpus into blocks and metadata, and report what was lost or left empty.

    uv run python -m enterprise_qa.parsing.run check [--source slack] [--sample 0.1]
    uv run python -m enterprise_qa.parsing.run build [--force]
    uv run python -m enterprise_qa.parsing.run show DOC_ID

`check` writes nothing. `build` writes data/cache/parsed/documents.parquet.
"""

import argparse
import json
import statistics
import tempfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from importlib import import_module
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import duckdb
from tqdm import tqdm

from enterprise_qa.config import load_config
from enterprise_qa.originals import Original, iter_originals
from enterprise_qa.parsing.base import (
    ParsedDocument,
    Parser,
    as_text,
    content_fields,
    missing_words,
    words,
)
from enterprise_qa.parsing.extras import extra_blocks

MODULES = {
    "slack": "chat", "gmail": "chat", "fireflies": "chat",
    "linear": "tickets", "jira": "tickets", "github": "tickets", "hubspot": "tickets",
    "confluence": "pages", "google_drive": "pages",
}  # fmt: skip
METADATA = (
    "title", "container", "author", "people", "created_at", "updated_at", "status", "labels",
)  # fmt: skip


def parser_for(source: str) -> Parser:
    module = import_module(f"enterprise_qa.parsing.{MODULES[source]}")
    return getattr(module, f"parse_{source}")


def parse(original: Original) -> ParsedDocument:
    record = json.loads(original.raw)
    parsed = parser_for(original.source)(record, original.path)
    return parsed.model_copy(update={"extra_blocks": extra_blocks(record, original.source)})


def merge(parts: list[ParsedDocument]) -> ParsedDocument:
    """Join documents that share an id, as `data.iter_documents` does. Metadata is the first's.

    Each part's title becomes the outermost heading of its blocks, to tell the parts apart.
    """
    if len(parts) == 1:
        return parts[0]
    blocks = [
        block.model_copy(update={"headings": (part.title, *block.headings)})
        for part in parts
        for block in part.blocks
    ]
    title = " / ".join(p.title for p in parts)
    extra = tuple(block for part in parts for block in part.extra_blocks)
    update = {"title": title, "blocks": tuple(blocks), "extra_blocks": extra}
    return parts[0].model_copy(update=update)


@dataclass
class Stats:
    """What `check` records about one document."""

    doc_id: str
    source: str
    path: str
    blocks: int = 0
    largest: int = 0  # characters in the largest block
    filled: list[str] = field(default_factory=list)
    words: int = 0
    missing: dict[str, int] = field(default_factory=dict)
    error: str | None = None


def measure(original: Original) -> Stats:
    stats = Stats(original.doc_id, original.source, original.path)
    try:
        record = json.loads(original.raw)
        parsed = parser_for(original.source)(record, original.path)
    except Exception as error:  # report every failure instead of stopping at the first
        stats.error = f"{type(error).__name__}: {error}"
        return stats
    stats.blocks = len(parsed.blocks)
    stats.largest = max((len(b.text) for b in parsed.blocks), default=0)
    stats.filled = [name for name in METADATA if getattr(parsed, name)] + list(parsed.fields)
    stats.words = sum(words("\n".join(as_text(record[n]) for n in content_fields(record))).values())
    stats.missing = dict(missing_words(record, parsed))
    return stats


def report(all_stats: Iterable[Stats]) -> None:
    by_source: dict[str, list[Stats]] = defaultdict(list)
    for stats in all_stats:
        by_source[stats.source].append(stats)
    for source, rows in by_source.items():
        failed = [s for s in rows if s.error]
        good = [s for s in rows if not s.error]
        print(f"\n## {source}: {len(rows):,} documents, {len(failed)} failed to parse")
        for s in failed[:5]:
            print(f"   {s.doc_id} {s.error}")
        if not good:
            continue
        lossy = sorted((s for s in good if s.missing), key=lambda s: -sum(s.missing.values()))
        lost, total = sum(sum(s.missing.values()) for s in good), sum(s.words for s in good)
        print(
            f"words lost: {lost:,} of {total:,} ({lost / max(total, 1):.4%}) in {len(lossy):,} docs"
        )
        for s in lossy[:5]:
            print(f"   {s.doc_id} {Counter(s.missing).most_common(6)}")
        blocks = [s.blocks for s in good]
        single = sum(b == 1 for b in blocks) / len(good)
        largest = statistics.quantiles([s.largest for s in good], n=20)[18] if len(good) > 1 else 0
        print(
            f"blocks: median {statistics.median(blocks):.0f}, max {max(blocks)}, "
            f"none {blocks.count(0)}, only one {single:.1%}; P95 largest block {largest:,.0f} chars"
        )
        filled = Counter(name for s in good for name in s.filled)
        print("filled: " + ", ".join(f"{n} {filled[n] / len(good):.0%}" for n in METADATA))
        extra = [f"{n} {c / len(good):.0%}" for n, c in filled.most_common() if n not in METADATA]
        print("fields: " + (", ".join(extra) or "none"))


def sampled(originals: Iterable[Original], source: str | None, share: float) -> Iterator[Original]:
    """The same documents every time for a given share."""
    for o in originals:
        if source in (None, o.source) and zlib.crc32(o.doc_id.encode()) < share * 2**32:
            yield o


def build(out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as folder, Pool() as pool:
        lines = Path(folder) / "parsed.jsonl"
        parsed = pool.imap(parse, iter_originals(), chunksize=500)
        with lines.open("w") as file:
            for _, parts in groupby(tqdm(parsed, unit="doc", mininterval=5), lambda d: d.doc_id):
                doc = merge(list(parts))
                row = {"doc_id": doc.doc_id, "source": doc.source, "parsed": doc.model_dump_json()}
                file.write(json.dumps(row) + "\n")
                count += 1
        part = Path(folder) / "parsed.parquet"
        duckdb.execute(
            f"""copy (select doc_id, source, parsed from read_json(
                        '{lines}', format = 'newline_delimited', maximum_object_size = 33554432,
                        columns = {{doc_id: 'VARCHAR', source: 'VARCHAR', parsed: 'VARCHAR'}})
                      order by doc_id)
                to '{part}' (format parquet, compression zstd, row_group_size 20000)"""
        )
        part.replace(out)
    return count


def iter_parsed(
    doc_ids: set[str] | None = None, batch_size: int = 2_000
) -> Iterator[ParsedDocument]:
    """Stream what `build` wrote, ordered by doc_id, for all documents or only the given ones."""
    connection = duckdb.connect()
    where = ""
    if doc_ids is not None:
        connection.execute("create temp table wanted (doc_id varchar)")
        connection.execute("insert into wanted select unnest(?)", [sorted(doc_ids)])
        where = "where doc_id in (select doc_id from wanted)"
    cursor = connection.execute(
        f"select parsed from read_parquet(?) {where} order by doc_id",
        [str(load_config().paths.parsed)],
    )
    while rows := cursor.fetchmany(batch_size):
        for (parsed,) in rows:
            yield ParsedDocument.model_validate_json(parsed)


def main() -> None:
    cli = argparse.ArgumentParser(description="parse the corpus into blocks and metadata")
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="measure lost text and empty metadata")
    check.add_argument("--source", choices=sorted(MODULES))
    check.add_argument("--sample", type=float, default=1.0, help="share of documents to parse")
    make = commands.add_parser("build", help="write every parsed document")
    make.add_argument("--force", action="store_true")
    show = commands.add_parser("show", help="print one parsed document")
    show.add_argument("doc_id")
    args = cli.parse_args()

    if args.command == "check":
        with Pool() as pool:
            chosen = sampled(iter_originals(), args.source, args.sample)
            report(pool.imap(measure, chosen, chunksize=500))
    elif args.command == "show":
        doc = merge([parse(o) for o in iter_originals({args.doc_id})])
        print(doc.model_dump_json(indent=2, exclude={"blocks", "extra_blocks"}))
        for block in (*doc.blocks, *doc.extra_blocks):
            extra = "not searched: " if block in doc.extra_blocks else ""
            print(f"\n--- {extra}{block.kind} {' > '.join(block.headings)}\n{block.render()}")
    else:
        out = load_config().paths.parsed
        if out.exists() and not args.force:
            print(f"{out} exists, skipping")
            return
        print(f"wrote {build(out):,} documents to {out}")


if __name__ == "__main__":
    main()
