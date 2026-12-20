#!/bin/sh
# Every step of the Gate B comparison. Finished steps and finished parts are skipped, so after
# an interruption run it again: scripts/run_chunking_experiment.sh
set -e
cd "$(dirname "$0")/.."
run() { uv run --group embeddings python "$@"; }

for s in whole fixed-400 blocks-400 blocks-200 child-128 blocks-400-untitled; do
    run -m enterprise_qa.chunking build $s
done
for s in blocks-400 fixed-400 whole child-128; do run -m enterprise_qa.dense $s; done
run -m enterprise_qa.chunking build semantic-400
for s in semantic-400 blocks-200 blocks-400-untitled; do run -m enterprise_qa.dense $s; done
run -m enterprise_qa.chunk_eval search \
    whole fixed-400 blocks-400 blocks-200 semantic-400 child-128 blocks-400-untitled
run -m enterprise_qa.chunk_eval report --json data/cache/metrics/chunking-dev.json
run scripts/check_long_context.py
