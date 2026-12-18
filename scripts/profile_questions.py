"""Profile the EnterpriseRAG-Bench question set: labels, gold-doc counts, examples."""

import sys
from pathlib import Path

import duckdb

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/enterprise-rag-bench")
Q = f"read_parquet('{DATA}/questions.parquet')"

duckdb.sql(f"describe select * from {Q}").show()
duckdb.sql(f"""
    select question_type, count(*) n,
           min(len(expected_doc_ids)) min_gold, median(len(expected_doc_ids)) med_gold,
           max(len(expected_doc_ids)) max_gold, round(avg(len(answer_facts)), 1) avg_facts,
           round(avg(length(gold_answer))) avg_answer_chars
    from {Q} group by 1 order by n desc""").show()
duckdb.sql(f"""
    select s source, count(*) questions
    from (select unnest(source_types) s from {Q}) group by 1 order by 2 desc""").show()
for row in duckdb.sql(f"""
    select question_type, question, gold_answer, answer_facts, expected_doc_ids
    from {Q} qualify row_number() over (partition by question_type order by question_id) = 1
    """).fetchall():
    print(f"\n[{row[0]}] gold={len(row[4])}\nQ: {row[1]}\nA: {row[2][:500]}\nFacts: {row[3][:3]}")
