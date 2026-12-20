"""Pack the benchmark's original JSON files, which hold the metadata, into one parquet file.

The Hugging Face copy keeps only title and content. The GitHub repo also has authors, dates,
channels and unflattened messages, as about 512,000 small files. They are read straight from the
repo archive and never unpacked. Only files under `generated_data/sources/` are taken: the repo
also holds the notes the documents were generated from, which would leak answers.

    uv run python -m enterprise_qa.originals [--force]
"""

import argparse
import json
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import duckdb
from pydantic import BaseModel
from tqdm import tqdm

from enterprise_qa.config import load_config
from enterprise_qa.schemas import Source

COMMIT = "1c78f18677c36188815ed58ecfd80e0b34646b79"
ARCHIVE_URL = f"https://codeload.github.com/onyx-dot-app/EnterpriseRAG-Bench/tar.gz/{COMMIT}"


class Original(BaseModel):
    """One original JSON file, not yet interpreted."""

    doc_id: str
    source: Source
    path: str  # relative to generated_data/sources, e.g. "slack/eng-infra/2025-01-03.json"
    raw: str


def source_path(member_name: str) -> str | None:
    """Path under generated_data/sources, or None for any file that is not a document."""
    _root, _, inner = member_name.partition("/")
    prefix = "generated_data/sources/"
    if not inner.startswith(prefix) or not inner.endswith(".json"):
        return None
    return inner.removeprefix(prefix)


def read_archive(archive: Path) -> Iterator[Original]:
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            path = source_path(member.name) if member.isfile() else None
            if path is None:
                continue
            file = tar.extractfile(member)
            assert file is not None
            raw = file.read().decode("utf-8")
            yield Original(
                doc_id=json.loads(raw)["dataset_doc_uuid"],
                source=path.split("/", 1)[0],  # type: ignore[arg-type]  # pydantic checks it
                path=path,
                raw=raw,
            )


def write_parquet(originals: Iterator[Original], out: Path) -> int:
    """Write sorted by doc_id, so reading a subset touches few blocks. Returns the row count."""
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        lines = Path(folder) / "originals.jsonl"
        count = 0
        with lines.open("w") as file:
            for original in originals:
                file.write(original.model_dump_json() + "\n")
                count += 1
        part = Path(folder) / "originals.parquet"
        duckdb.execute(
            f"""copy (select doc_id, source, path, raw from read_json(
                        '{lines}', format = 'newline_delimited', maximum_object_size = 33554432,
                        columns = {{doc_id: 'VARCHAR', source: 'VARCHAR',
                                    path: 'VARCHAR', raw: 'VARCHAR'}})
                      order by doc_id, path)
                to '{part}' (format parquet, compression zstd, row_group_size 20000)"""
        )
        part.replace(out)
    return count


def iter_originals(doc_ids: set[str] | None = None, batch_size: int = 5_000) -> Iterator[Original]:
    """Stream originals ordered by doc_id. Four ids appear twice, always next to each other."""
    connection = duckdb.connect()
    where = ""
    if doc_ids is not None:
        connection.execute("create temp table wanted (doc_id varchar)")
        connection.execute("insert into wanted select unnest(?)", [sorted(doc_ids)])
        where = "where doc_id in (select doc_id from wanted)"
    cursor = connection.execute(
        f"select doc_id, source, path, raw from read_parquet(?) {where} order by doc_id, path",
        [str(load_config().paths.originals)],
    )
    while rows := cursor.fetchmany(batch_size):
        for doc_id, source, path, raw in rows:
            yield Original(doc_id=doc_id, source=source, path=path, raw=raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="pack the original JSON files into parquet")
    parser.add_argument("--force", action="store_true", help="rebuild an existing file")
    args = parser.parse_args()

    paths = load_config().paths
    if paths.originals.exists() and not args.force:
        print(f"{paths.originals} exists, skipping")
        return
    if not paths.archive.exists():
        print(f"downloading {ARCHIVE_URL}")
        part = paths.archive.with_suffix(".part")
        urllib.request.urlretrieve(ARCHIVE_URL, part)
        part.replace(paths.archive)
    count = write_parquet(tqdm(read_archive(paths.archive), unit="doc"), paths.originals)
    print(f"wrote {count:,} documents to {paths.originals}")


if __name__ == "__main__":
    main()
