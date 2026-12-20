from datetime import UTC, datetime

import pytest

from enterprise_qa.parsing.base import (
    Block,
    ParsedDocument,
    fix_newlines,
    missing_words,
    parse_time,
    pick,
    render_blocks,
    unique,
)
from enterprise_qa.parsing.run import merge


@pytest.mark.parametrize(
    ("broken", "fixed"),
    [
        (r"Purpose:\nQuick triage\n- item", "Purpose:\nQuick triage\n- item"),
        (r"url=\"<signed>\"\nretry", 'url="<signed>"\nretry'),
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


def document(path: str, *blocks: Block) -> ParsedDocument:
    return ParsedDocument(doc_id="d", source="confluence", title=path, path=path, blocks=blocks)


def test_headings_are_printed_once_and_a_chunk_starts_with_its_full_path():
    check = Block(kind="section", text="Check alerts.", headings=("Rollback", "Step 1"))
    revert = Block(kind="section", text="Revert.", headings=("Rollback", "Step 2"))
    reply = Block(kind="comment", text="Done", headings=("Comments",), author="Maya", at="10:05")
    thanks = Block(kind="comment", text="Thanks", headings=("Comments",), author="Ben")
    assert render_blocks([check, revert, reply, thanks]) == (
        "Rollback\nStep 1\nCheck alerts.\n\nStep 2\nRevert.\n\n"
        "Comments\nMaya (10:05): Done\n\nBen: Thanks"
    )
    assert render_blocks([revert]) == "Rollback\nStep 2\nRevert."


def test_container_is_the_folder():
    assert document("confluence/eng-sre/runbooks/a.json").container == "eng-sre/runbooks"
    assert document("hubspot/acme.json").container is None


def test_documents_sharing_an_id_are_joined_under_their_titles():
    block = Block(kind="section", text="Text.", headings=("Scope",))
    joined = merge([document("confluence/x/a", block), document("confluence/x/b", block)])
    assert joined.title == "confluence/x/a / confluence/x/b"
    assert [b.headings for b in joined.blocks] == [
        ("confluence/x/a", "Scope"),
        ("confluence/x/b", "Scope"),
    ]


def test_missing_words_counts_text_lost_by_a_parser():
    record = {"content_field_names": ["notes", "gone"], "notes": "Maya: ship it, ship it now"}
    block = Block(kind="message", author="Maya", text="ship it")
    parsed = ParsedDocument(
        doc_id="d", source="slack", title="t", path="slack/t.json", blocks=(block,)
    )
    assert dict(missing_words(record, parsed)) == {"ship": 1, "it": 1, "now": 1}
