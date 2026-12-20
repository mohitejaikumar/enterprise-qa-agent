from datetime import UTC, datetime

import pytest

from enterprise_qa.parsing.base import (
    Block,
    ParsedDocument,
    fix_newlines,
    missing_words,
    parse_time,
    pick,
    unique,
)


@pytest.mark.parametrize(
    ("broken", "fixed"),
    [
        (r"Purpose:\nQuick triage\n- item", "Purpose:\nQuick triage\n- item"),
        (
            "a real break\nthen " + r"a broken one\n\nNext",
            "a real break\nthen a broken one\n\nNext",
        ),
        ("steps:\n" + r"- one\n- two", "steps:\n- one\n- two"),
        ('run\nprintf("done' + r'\n")', 'run\nprintf("done' + r'\n")'),
    ],
)
def test_fix_newlines_repairs_breaks_but_not_code(broken, fixed):
    assert fix_newlines(broken) == fixed


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-01-22", datetime(2025, 1, 22, tzinfo=UTC)),
        ("2024-04-16T16:12:00Z", datetime(2024, 4, 16, 16, 12, tzinfo=UTC)),
        ("2026-06-25T09:12:00-07:00", datetime(2026, 6, 25, 16, 12, tzinfo=UTC)),
        ("1752467890", datetime(2025, 7, 14, 4, 38, 10, tzinfo=UTC)),
        (1752467890, datetime(2025, 7, 14, 4, 38, 10, tzinfo=UTC)),
        ("2026-W06 or so", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_time(value, expected):
    assert parse_time(value) == expected


def test_metadata_helpers_skip_empty_values_and_repeats():
    record = {"region": "us", "deal": "", "links": ["a", "", "b"], "n": 4}
    assert pick(record, "region", "deal", "links", "n", "absent") == {
        "region": "us", "links": "a, b", "n": "4",
    }  # fmt: skip
    assert unique("Maya", ["Ben", "Maya", ""], None) == ("Maya", "Ben")


def test_missing_words_counts_text_lost_by_a_parser():
    record = {"content_field_names": ["notes", "gone"], "notes": "Maya: ship it, ship it now"}
    block = Block(kind="message", author="Maya", text="ship it")
    parsed = ParsedDocument(
        doc_id="d", source="slack", title="t", path="slack/t.json", blocks=(block,)
    )
    assert dict(missing_words(record, parsed)) == {"ship": 1, "it": 1, "now": 1}
