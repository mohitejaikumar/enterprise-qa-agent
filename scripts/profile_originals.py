"""Show which fields each source's original JSON files hold, how often, and what they look like.

uv run python scripts/profile_originals.py [--source slack] [--min-share 0.02]
"""

import argparse
import json
from collections import Counter, defaultdict

from enterprise_qa.originals import iter_originals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source")
    parser.add_argument("--min-share", type=float, default=0.02)
    args = parser.parse_args()

    totals: Counter[str] = Counter()
    filled: dict[str, Counter[str]] = defaultdict(Counter)
    kinds: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    examples: dict[tuple[str, str], str] = {}
    for original in iter_originals():
        source = original.source
        if args.source and source != args.source:
            continue
        totals[source] += 1
        for field, value in json.loads(original.raw).items():
            kind = type(value).__name__
            if isinstance(value, list) and value:
                kind += f"[{type(value[0]).__name__}]"
            kinds[source, field][kind] += 1
            if value not in (None, "", [], {}):
                filled[source][field] += 1
                examples.setdefault((source, field), json.dumps(value, ensure_ascii=False)[:110])

    for source, total in totals.most_common():
        print(f"\n## {source}: {total:,} documents")
        rare = 0
        for field, count in filled[source].most_common():
            if count / total < args.min_share:
                rare += 1
                continue
            types = ", ".join(f"{k} {v / total:.0%}" for k, v in kinds[source, field].most_common())
            print(f"{field:28} {count / total:6.1%}  {types:32} {examples[source, field]}")
        print(f"({rare} fields below {args.min_share:.0%})")


if __name__ == "__main__":
    main()
