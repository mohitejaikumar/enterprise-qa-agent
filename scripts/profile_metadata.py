"""Measure which metadata is recoverable from release filenames and from the Hugging Face text."""

import glob
import json
import re
import sys
import zipfile
from pathlib import Path

import duckdb

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/enterprise-rag-bench")
PATTERNS = {
    "slack": r"__\d{10}-",  # unix timestamp
    "gmail": r"__\d{8}-",  # yyyymmdd
    "fireflies": r"__\d{4}-\d{2}-\d{2}-",
    "jira": r"__[A-Z]+-\d+-",
    "linear": r"__[A-Z]+-\d+-",
    "github": r"__pr-\d+-",
}

con = duckdb.connect()
docs = f"read_parquet('{DATA}/documents.parquet')"
for path in sorted(glob.glob(str(DATA / "release-samples/*_slice_*.zip"))):
    source = Path(path).name.split("_slice_")[0]
    names = [n for n in zipfile.ZipFile(path).namelist() if n.endswith(".txt")]
    pattern = PATTERNS.get(source)
    hits = sum(bool(re.search(pattern, n)) for n in names) if pattern else 0
    if source == "slack":
        stamps = sorted(int(m[1]) for n in names if (m := re.search(r"__(\d{10})-", n)))
        in_range = sum(1_704_067_200 <= t < 1_861_920_000 for t in stamps)  # 2024 through 2028
        print(f"slack timestamps dated 2024-2028: {in_range}/{len(stamps)}")
    print(
        f"{source:13} filename id/date in {hits}/{len(names)}"
        f"  e.g. {names[-1].split('__')[-1][:70]}"
    )

# Leading "label:" lines show which fields the Hugging Face copy kept as text.
con.sql(f"""
    with labels as (
        select source_type, doc_id, unnest(regexp_extract_all(content, '(?m)^([a-z_]+):$', 1)) l
        from {docs} using sample 60000 rows (reservoir, 1))
    select source_type, l as field, count(distinct doc_id) docs from labels group by 1, 2
    qualify row_number() over (partition by source_type order by docs desc) <= 5
    order by 1, 3 desc""").show(max_rows=60)

for line in open(DATA / "extra_questions.jsonl").read().splitlines()[:6]:
    q = json.loads(line)
    text = con.execute(
        f"select content from {docs} where doc_id = ?", [q["expected_doc_ids"][0]]
    ).fetchall()
    print(
        f"\nQ: {q['question']}\nA: {q['gold_answer']}"
        f"\nHF text: {text[0][0][:260]!r} ... {text[0][0][-260:]!r}"
        if text
        else f"\nMISSING {q}"
    )
