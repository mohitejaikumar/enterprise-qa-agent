"""Profile the EnterpriseRAG-Bench corpus: size and length per source type.

Accepts a local path or an https:// URL to the documents parquet file.
"""

import sys

import duckdb

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/enterprise-rag-bench/documents.parquet"

duckdb.sql(f"""
    select path_in_schema col, count(*) row_groups, sum(num_values) n,
           round(sum(total_compressed_size) / 1e6) mb_compressed,
           round(sum(total_uncompressed_size) / 1e6) mb_raw
    from parquet_metadata('{PATH}') group by 1 order by mb_raw desc""").show()

# Characters / 4 is a rough token estimate; exact counts need each model's own tokenizer.
duckdb.sql(f"""
    select coalesce(source_type, 'TOTAL') source, count(*) docs,
           round(sum(length(content)) / 4e6, 1) est_m_tokens,
           round(median(length(content)) / 4) p50_tok,
           round(quantile_cont(length(content), 0.95) / 4) p95_tok,
           round(max(length(content)) / 4) max_tok
    from read_parquet('{PATH}') group by rollup (source_type) order by docs desc""").show()
