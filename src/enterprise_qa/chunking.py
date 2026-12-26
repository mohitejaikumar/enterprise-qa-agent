"""Cut parsed documents into chunks, the units that search returns.

Every strategy shares one size limit and puts the document title in front of every chunk, so a
difference in scores comes from where the cuts are. Sizes are tokens of the embedding model.

    uv run --group embeddings python -m enterprise_qa.chunking build STRATEGY [--full] [--force]
    uv run --group embeddings python -m enterprise_qa.chunking show STRATEGY DOC_ID

`build` covers the 50K subset and writes data/cache/chunks/STRATEGY.parquet; with --full it covers
all 511,962 documents and writes STRATEGY-full.parquet.
"""

import argparse
import json
import re
import statistics
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, partial
from itertools import batched
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from enterprise_qa.config import load_config
from enterprise_qa.eval_sets import load_subset
from enterprise_qa.parsing.base import Block, ParsedDocument, render_blocks
from enterprise_qa.parsing.run import iter_parsed

Span = tuple[int, int]
Tokenize = Callable[[str], Sequence[Span]]  # character span of every token
Similarities = Callable[[list[str]], Sequence[float]]  # of each text with the one after it

BREAKS = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+")  # paragraph, line, sentence
SENTENCE_BREAK = r"\n+|(?<=[.!?])\s+"


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str
    text: str  # without the title
    tokens: int  # of text
    parent_id: str | None = None  # the larger chunk to show the model, when it is not this one

    @property
    def titled(self) -> str:
        return f"{self.title}\n\n{self.text}"


@dataclass(frozen=True)
class Strategy:
    method: Literal["whole", "fixed", "blocks", "semantic"]
    size: int = 400  # most tokens in a chunk
    overlap: int = 0  # tokens repeated from the chunk before
    parent: int | None = None  # size of the block-aware chunk shown to the model
    titled: bool = True  # whether the title is searched with the chunk
    extras: bool = False  # whether useful fields the benchmark does not search are added


STRATEGIES = {
    "whole": Strategy("whole"),
    "fixed-400": Strategy("fixed", overlap=60),
    "blocks-400": Strategy("blocks"),
    "blocks-200": Strategy("blocks", size=200),
    "blocks-800": Strategy("blocks", size=800),  # for models that read more than 512 tokens
    "semantic-400": Strategy("semantic"),
    "child-128": Strategy("blocks", size=128, parent=400),
    "blocks-400-untitled": Strategy("blocks", titled=False),
    "blocks-400-extras": Strategy("blocks", extras=True),  # Phase 2: extra_blocks searched too
    "whole-extras": Strategy("whole", extras=True),  # gold text when extras are compared
}


@cache
@cache  # loading takes about a second; the app cuts a chunk on most questions
def load_tokenizer() -> Tokenize:
    from transformers import AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()  # it warns about every text longer than the model's input
    tokenizer = AutoTokenizer.from_pretrained(load_config().chunking.model)

    def tokenize(text: str) -> list[Span]:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return encoded["offset_mapping"]

    return tokenize


def windows(text: str, size: int, overlap: int, tokenize: Tokenize) -> list[str]:
    """Slices of `size` tokens, each starting `overlap` tokens before the last one ended."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and below size")
    spans = tokenize(text)
    slices = []
    for start in range(0, len(spans), size - overlap):
        part = spans[start : start + size]
        slices.append(text[part[0][0] : part[-1][1]])
        if start + size >= len(spans):
            break
    return slices


def split_text(
    text: str, size: int, tokenize: Tokenize, breaks: Sequence[str] = BREAKS
) -> list[str]:
    """Pieces of at most `size` tokens, cut at paragraphs, else lines, sentences, then anywhere."""
    if len(tokenize(text)) <= size:
        return [text]
    if not breaks:
        return windows(text, size, 0, tokenize)
    pieces: list[str] = []
    start = end = used = 0
    for s, e in _parts(text, breaks[0]):
        n = len(tokenize(text[s:e]))
        if used and used + n > size:
            pieces.append(text[start:end])
            used = 0
        if n > size:
            pieces += split_text(text[s:e], size, tokenize, breaks[1:])
            continue
        if not used:
            start = s
        end, used = e, used + n
    if used:
        pieces.append(text[start:end])
    return pieces


def _parts(text: str, pattern: str) -> list[Span]:
    """Spans of the non-blank text between matches of a pattern."""
    spans, start = [], 0
    for match in re.finditer(pattern, text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def fit_blocks(blocks: Iterable[Block], size: int, tokenize: Tokenize) -> list[Block]:
    """Split the blocks that are too large. Each part keeps the author, time and headings."""
    fitted: list[Block] = []
    for block in blocks:
        extra = len(tokenize(render_blocks([block]))) - len(tokenize(block.text))
        # Long headings must not squeeze the text down to slivers, so it gets at least half.
        room = max(size - extra, size // 2)
        texts = split_text(block.text, room, tokenize)
        fitted += (block.model_copy(update={"text": text}) for text in texts)
    return fitted


def pack_blocks(blocks: Iterable[Block], size: int, tokenize: Tokenize) -> list[list[Block]]:
    """Join neighbouring blocks for as long as they fit."""
    packs: list[list[Block]] = []
    used = 0
    for block in blocks:
        alone = len(tokenize(render_blocks([block])))
        if packs:
            before = packs[-1][-1]
            # What this block adds after `before`, whose open headings are not printed again.
            both = len(tokenize(render_blocks([before, block])))
            added = both - len(tokenize(render_blocks([before])))
            if used + added <= size:
                packs[-1].append(block)
                used += added
                continue
        packs.append([block])
        used = alone
    return packs


def semantic_chunks(
    text: str, size: int, tokenize: Tokenize, similarities: Similarities
) -> list[str]:
    """Cut where neighbouring sentences are least alike, until every chunk fits.

    Both sides of a cut keep at least a quarter of `size` where possible, or single odd
    sentences would become chunks of their own.
    """
    spans = [
        (s + offset, s + offset + len(piece))
        for s, e in _parts(text, SENTENCE_BREAK)
        for offset, piece in _located(text[s:e], split_text(text[s:e], size, tokenize))
    ]
    counts = [len(tokenize(text[s:e])) for s, e in spans]
    alike = similarities([text[s:e] for s, e in spans]) if len(spans) > 1 else []
    chunks: list[str] = []

    def cut(first: int, last: int) -> None:
        total = sum(counts[first:last])
        if total <= size:
            chunks.append(text[spans[first][0] : spans[last - 1][1]])
            return
        options, before = [], 0
        for i in range(first + 1, last):
            before += counts[i - 1]
            too_small = min(before, total - before) < size // 4
            options.append((too_small, alike[i - 1], i))
        _, _, at = min(options)
        cut(first, at)
        cut(at, last)

    if spans:
        cut(0, len(spans))
    return chunks


def _located(text: str, pieces: list[str]) -> Iterator[tuple[int, str]]:
    start = 0
    for piece in pieces:
        start = text.index(piece, start)
        yield start, piece
        start += len(piece)


def chunk_document(
    doc: ParsedDocument,
    strategy: Strategy,
    tokenize: Tokenize,
    similarities: Similarities | None = None,
) -> list[Chunk]:
    def chunk(text: str, n: int, parent_id: str | None = None) -> Chunk:
        return Chunk(
            chunk_id=f"{doc.doc_id}#{n}",
            doc_id=doc.doc_id,
            title=doc.title,
            text=text,
            tokens=len(tokenize(text)),
            parent_id=parent_id,
        )

    # extra blocks go last, so the chunks before them keep their ids and text
    blocks = (*doc.blocks, *doc.extra_blocks) if strategy.extras else doc.blocks
    if strategy.method == "blocks":
        if strategy.parent is None:
            packs = pack_blocks(
                fit_blocks(blocks, strategy.size, tokenize), strategy.size, tokenize
            )
            return [chunk(render_blocks(pack), n) for n, pack in enumerate(packs)]
        parents = pack_blocks(
            fit_blocks(blocks, strategy.parent, tokenize), strategy.parent, tokenize
        )
        children: list[Chunk] = []
        for n, parent in enumerate(parents):
            small = fit_blocks(parent, strategy.size, tokenize)
            for pack in pack_blocks(small, strategy.size, tokenize):
                children.append(chunk(render_blocks(pack), len(children), f"{doc.doc_id}#{n}"))
        return children

    if strategy.extras and strategy.method not in ("blocks", "whole"):
        raise ValueError("extra blocks are only added to block-aware or whole chunks")
    if strategy.method == "whole":
        texts = [render_blocks(blocks)]
    elif strategy.method == "fixed":
        texts = windows(doc.text, strategy.size, strategy.overlap, tokenize)
    else:
        if similarities is None:
            raise ValueError("semantic chunking needs a similarity function")
        texts = semantic_chunks(doc.text, strategy.size, tokenize, similarities)
    return [chunk(text, n) for n, text in enumerate(texts)]


def chunks_path(name: str) -> Path:
    return load_config().paths.cache / "chunks" / f"{name}.parquet"


def load_chunks(name: str) -> list[Chunk]:
    rows = duckdb.execute(
        "select chunk_id, doc_id, title, text, tokens, parent_id from read_parquet(?) order by n",
        [str(chunks_path(name))],
    ).fetchall()
    fields = ("chunk_id", "doc_id", "title", "text", "tokens", "parent_id")
    return [Chunk.model_construct(**dict(zip(fields, row, strict=True))) for row in rows]


def _chunk_with_tokenizer(strategy: Strategy, doc: ParsedDocument) -> list[Chunk]:
    return chunk_document(doc, strategy, load_tokenizer())


def chunk_all(docs: Iterable[ParsedDocument], strategy: Strategy) -> Iterator[list[Chunk]]:
    if strategy.method != "semantic":
        with Pool() as pool:
            yield from pool.imap(partial(_chunk_with_tokenizer, strategy), docs, chunksize=100)
        return

    from enterprise_qa.dense import Embedder

    embedder, tokenize = Embedder(load_config().chunking.model), load_tokenizer()
    for batch in batched(docs, 1_000):
        # The model is fast only on large batches: collect the sentences first, then cut.
        sentences: dict[str, int] = {}

        def collect(texts: list[str], seen: dict[str, int] = sentences) -> list[float]:
            for text in texts:
                seen.setdefault(text, len(seen))
            return [0.0] * (len(texts) - 1)

        for doc in batch:
            semantic_chunks(doc.text, strategy.size, tokenize, collect)
        vectors = embedder.encode(list(sentences))

        def similarities(texts: list[str], v=vectors, seen=sentences) -> list[float]:
            rows = v[[seen[text] for text in texts]]
            return (rows[:-1] * rows[1:]).sum(axis=1).tolist()

        for doc in batch:
            yield chunk_document(doc, strategy, tokenize, similarities)


def build(name: str, out: Path, full: bool = False) -> list[int]:
    """Write every chunk of the subset (or of every document) and return their sizes in tokens."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subset, sizes = (None if full else load_subset()), []
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        lines, part = Path(folder) / "chunks.jsonl", Path(folder) / "chunks.parquet"
        with lines.open("w") as file:
            chunked = chunk_all(iter_parsed(subset), STRATEGIES[name])
            total = len(subset) if subset is not None else None
            for chunks in tqdm(chunked, total=total, unit="doc", mininterval=10):
                for chunk in chunks:
                    file.write(json.dumps({"n": len(sizes), **chunk.model_dump()}) + "\n")
                    sizes.append(chunk.tokens)
        duckdb.execute(
            f"""copy (select * from read_json('{lines}', format = 'newline_delimited',
                        maximum_object_size = 33554432,
                        columns = {{n: 'BIGINT', chunk_id: 'VARCHAR', doc_id: 'VARCHAR',
                                    title: 'VARCHAR', text: 'VARCHAR', tokens: 'INTEGER',
                                    parent_id: 'VARCHAR'}}) order by n)
                to '{part}' (format parquet, compression zstd)"""
        )
        part.replace(out)
    return sizes


def main() -> None:
    cli = argparse.ArgumentParser(description="cut parsed documents into chunks")
    commands = cli.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="chunk the 50K subset")
    make.add_argument("strategy", choices=STRATEGIES)
    make.add_argument("--full", action="store_true", help="every document, not only the subset")
    make.add_argument("--force", action="store_true")
    show = commands.add_parser("show", help="print the chunks of one document")
    show.add_argument("strategy", choices=STRATEGIES)
    show.add_argument("doc_id")
    args = cli.parse_args()

    if args.command == "show":
        for chunks in chunk_all(iter_parsed({args.doc_id}), STRATEGIES[args.strategy]):
            for chunk in chunks:
                parent = f" in {chunk.parent_id}" if chunk.parent_id else ""
                print(f"\n=== {chunk.chunk_id}{parent}, {chunk.tokens} tokens\n{chunk.text}")
        return
    out = chunks_path(f"{args.strategy}-full" if args.full else args.strategy)
    if out.exists() and not args.force:
        print(f"{out} exists, skipping")
        return
    sizes = build(args.strategy, out, args.full)
    q = statistics.quantiles(sizes, n=20)
    print(
        f"{args.strategy}: {len(sizes):,} chunks, {sum(sizes) / 1e6:.1f}M tokens, "
        f"P5 {q[0]:.0f}, median {statistics.median(sizes):.0f}, P95 {q[18]:.0f}, max {max(sizes)}"
    )


if __name__ == "__main__":
    main()
