"""Block sizes per source, and which original fields are neither searchable text nor metadata.

uv run python scripts/profile_blocks.py [--sample 0.1]
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict

from enterprise_qa.originals import iter_originals
from enterprise_qa.parsing.base import as_text, content_fields, render_blocks, words
from enterprise_qa.parsing.run import parse, sampled

DATES = ("_at", "_ts", "last_updated", "last_modified")
BENCHMARK_KEYS = {"title_field_name", "content_field_names", "dataset_doc_uuid"}


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--sample", type=float, default=0.1)
    args = cli.parse_args()

    sizes: dict[str, list[float]] = defaultdict(list)
    totals: Counter[str] = Counter()
    dropped: dict[str, Counter[str]] = defaultdict(Counter)
    for original in sampled(iter_originals(), None, args.sample):
        record, doc = json.loads(original.raw), parse(original)
        totals[doc.source] += 1
        sizes[doc.source] += [len(b.text) / 4 for b in doc.blocks]
        metadata = as_text(doc.model_dump(mode="json", exclude={"blocks", "extra_blocks"}))
        kept = words("\n".join([metadata, doc.text, render_blocks(doc.extra_blocks)]))
        for name, value in record.items():
            if name in BENCHMARK_KEYS or name in content_fields(record):
                continue
            # A date is stored in another format, so its digits may not match word for word.
            if words(as_text(value)).keys() - kept.keys() and not name.endswith(DATES):
                dropped[doc.source][name] += 1

    for source, total in totals.most_common():
        cuts = statistics.quantiles(sizes[source], n=20)
        print(f"\n{source}: block tokens (chars/4) median {cuts[9]:.0f}, P95 {cuts[18]:.0f}")
        rows = [
            f"{n} {c / total:.0%}" for n, c in dropped[source].most_common(9) if c / total > 0.01
        ]
        print("  not kept: " + (", ".join(rows) or "nothing above 1%"))


if __name__ == "__main__":
    main()
