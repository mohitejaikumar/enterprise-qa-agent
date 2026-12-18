"""Check gold-label integrity and what structure/metadata survives inside each source's text."""

import sys
from pathlib import Path

import duckdb

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/enterprise-rag-bench")
DOCS = f"read_parquet('{DATA}/documents.parquet')"
QUESTIONS = f"read_parquet('{DATA}/questions.parquet')"
ISO_DATE = "20[0-9]{2}-[0-9]{2}-[0-9]{2}"

print("distinct gold docs, gold docs missing from corpus:")
print(
    duckdb.sql(f"""
    with gold as (select distinct unnest(expected_doc_ids) doc_id from {QUESTIONS})
    select count(*), count(*) filter (where doc_id not in (select doc_id from {DOCS})) from gold
    """).fetchall()
)
print("duplicate doc ids, duplicate contents:")
print(
    duckdb.sql(f"""
    select count(*) - count(distinct doc_id), count(*) - count(distinct md5(content)) from {DOCS}
    """).fetchall()
)

duckdb.sql(f"""
    select source_type, count(*) docs,
           round(100 * avg(regexp_matches(content, '{ISO_DATE}')::int), 1) pct_iso_date,
           round(100 * avg(regexp_matches(left(content, 600), '{ISO_DATE}')::int), 1)
               pct_date_in_head,
           round(100 * avg(regexp_matches(content, '(?m)^#+ ')::int), 1) pct_md_heading,
           round(100 * avg((length(content) <= 2048)::int), 1) pct_under_512_tok
    from {DOCS} group by 1 order by docs desc""").show()

for source, title, content in duckdb.sql(f"""
    select source_type, title, content from {DOCS}
    qualify row_number() over (partition by source_type order by md5(doc_id)) = 1""").fetchall():
    print(f"\n##### {source} | {title}\n{content[:1100]}")
