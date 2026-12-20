from typing import Any

import pytest

from enterprise_qa.parsing.base import ParsedDocument, missing_words
from enterprise_qa.parsing.pages import parse_confluence, parse_google_drive

PATH = "confluence/eng-platform/runbooks/kv-cache-thrash.json"


def page(content: Any = "", **fields: Any) -> dict[str, Any]:
    return {
        "dataset_doc_uuid": "dsid_1",
        "title": "KV cache thrash",
        "title_field_name": "title",
        "content": content,
        "content_field_names": ["content"],
        **fields,
    }


def parse(content: Any, **fields: Any) -> ParsedDocument:
    """Parse a page and check that no word of it is lost."""
    record = page(content, **fields)
    parsed = parse_confluence(record, PATH)
    assert not missing_words(record, parsed)
    return parsed


def sections(content: Any, **fields: Any) -> list[tuple[tuple[str, ...], str]]:
    return [(block.headings, block.text) for block in parse(content, **fields).blocks]


def headings(content: Any, **fields: Any) -> list[tuple[str, ...]]:
    return [path for path, _ in sections(content, **fields)]


def test_markdown_headings_keep_their_full_path():
    text = (
        "Owner: Maya\n\n# Runbook\nIntro.\n## Rollback\nPin it.\n"
        "### Step 2\nDrain.\n## Contacts\nPage SRE."
    )
    assert sections(text) == [
        ((), "Owner: Maya"),
        (("Runbook",), "Intro."),
        (("Runbook", "Rollback"), "Pin it."),
        (("Runbook", "Rollback", "Step 2"), "Drain."),
        (("Runbook", "Contacts"), "Page SRE."),
    ]


def test_hash_comment_in_fenced_code_is_not_a_heading():
    code = "```bash\n# Drain the node\nkubectl drain gpu-7\n\n# Check it\nkubectl get nodes\n```"
    text = f"## Commands\n{code}\n\n## Contacts\nPage SRE."
    assert sections(text) == [(("Commands",), code), (("Contacts",), "Page SRE.")]


def test_wiki_headings_lose_only_their_marker():
    # In wiki markup "# " is a numbered list item.
    record = page("h1. Runbook\nIntro.\n\nh2. Steps\n# Drain the node\n# Restart it")
    parsed = parse_confluence(record, PATH)
    assert [(b.headings, b.text) for b in parsed.blocks] == [
        (("Runbook",), "Intro."),
        (("Runbook", "Steps"), "# Drain the node\n# Restart it"),
    ]
    assert set(missing_words(record, parsed)) == {"h1", "h2"}


@pytest.mark.parametrize(
    "text",
    [
        "Summary\n\nTTFT rose.\n\nRoot cause\n\nEviction storm.\n\nContacts (on-call)\n\nPage SRE.",
        "Summary:\nTTFT rose.\n\nRoot cause:\nEviction storm.\n\nContacts (on-call):\nPage SRE.",
        "Summary\n-------\nTTFT rose.\n\nRoot cause\n-------\nEviction storm.\n\n"
        "Contacts (on-call)\n-------\nPage SRE.",
        "=== Summary ===\nTTFT rose.\n\n=== Root cause ===\nEviction storm.\n\n"
        "=== Contacts (on-call) ===\nPage SRE.",
        "**Summary**\n\nTTFT rose.\n\n**Root cause**\n\nEviction storm.\n\n"
        "**Contacts (on-call)**\n\nPage SRE.",
    ],
    ids=["bare", "colon", "underlined", "banner", "bold"],
)
def test_plain_heading_styles(text: str):
    assert [(path, body.strip()) for path, body in sections(text)] == [
        (("Summary",), "TTFT rose."),
        (("Root cause",), "Eviction storm."),
        (("Contacts (on-call)",), "Page SRE."),
    ]


def test_numbered_main_sections_keep_their_steps_and_labels():
    text = (
        "Purpose\n\nKeep p99 low.\n\n"
        "1) Triage\n\nChecklist:\n- page SRE\n\nOpen Grafana.\n\n"
        "2) Mitigate\n\nEscalation:\n- page Maya\n\nScale up.\n\n"
        "3) Why did it fail?\n\nEviction.\n\n"
        "Appendix: log queries\n\nstatus:504"
    )
    assert headings(text) == [
        ("Purpose",),
        ("1) Triage",),
        ("2) Mitigate",),
        ("3) Why did it fail?",),
        ("Appendix: log queries",),
    ]


def test_lines_that_only_look_like_headings_stay_in_the_text():
    body = (
        "Note: only for hosted pools.\n\n"
        "Owner: Maya\n\n"
        "1. Drain the node.\n2. Restart the pod.\n\n"
        "Use the matrix below to decide:\n- p99 over 900 ms\n\n"
        "labels:\n  app: gateway\n\n"
        "def drain(node):\n    cordon(node)\n\n"
        "It should recover within a minute."
    )
    text = f"Rollback\n\n{body}\n\nContacts\n\nPage SRE."
    assert sections(text) == [(("Rollback",), body), (("Contacts",), "Page SRE.")]


def test_tables_stay_whole():
    table = (
        "| Tier | p99 |\n|------|-----|\n| Gold | 400 ms |\n\n"
        "| Tier | Cost |\n|---|---|\n| Gold | $4 |"
    )
    assert sections(f"SLO targets\n\n{table}\n\nContacts\n\nPage SRE.")[0] == (
        ("SLO targets",),
        table,
    )


def test_heading_without_text_is_kept_once_as_the_parent():
    text = (
        "Rollout checklist\n\n"
        "1) Pre-rollout\n\nFreeze.\n\n2) Canary\n\nSend 1%.\n\n3) Audit\n\nCompare.\n\n"
        "Contacts\n\nPage SRE."
    )
    parsed = parse(text)
    assert [b.headings for b in parsed.blocks] == [
        ("Rollout checklist", "1) Pre-rollout"),
        ("Rollout checklist", "2) Canary"),
        ("Rollout checklist", "3) Audit"),
        ("Contacts",),
    ]
    assert parsed.text.count("Rollout checklist") == 1


def test_dated_entries_belong_to_their_log():
    text = (
        "Context\n\nTrial.\n\nProgress notes (live)\n\nBelow.\n\n"
        "2026-02-20 (Day 1)\n\nStarted.\n\n2026-02-23 (Day 4)\n\nSlower.\n\nRisks\n\nNone."
    )
    assert headings(text) == [
        ("Context",),
        ("Progress notes (live)",),
        ("Progress notes (live)", "2026-02-20 (Day 1)"),
        ("Progress notes (live)", "2026-02-23 (Day 4)"),
        ("Risks",),
    ]


def test_long_section_is_split_at_its_numbered_parts():
    steps = "\n\n".join(f"{n}) Step title {n}\n\n{'Drain the node. ' * 60}" for n in (1, 2, 3))
    short = "\n\n".join(f"{n}) Step title {n}\n\nDrain the node." for n in (1, 2, 3))
    assert headings(f"## Triage\nFirst.\n\n{steps}\n\n## Contacts\nPage SRE.") == [
        ("Triage",),
        ("Triage", "1) Step title 1"),
        ("Triage", "2) Step title 2"),
        ("Triage", "3) Step title 3"),
        ("Contacts",),
    ]
    assert headings(f"## Triage\nFirst.\n\n{short}\n\n## Contacts\nPage SRE.") == [
        ("Triage",),
        ("Contacts",),
    ]


def test_long_page_without_blank_lines_is_split_at_its_labels():
    labels = ("Purpose", "Audience", "Risks")
    text = "\n".join(f"{label}:\n- {'keep p99 low ' * 70}" for label in labels)
    assert headings(text) == [("Purpose",), ("Audience",), ("Risks",)]


def test_page_indented_as_a_whole():
    text = "Summary:\n  TTFT rose.\n\n  Root cause:\n  Eviction storm."
    assert headings(text) == [("Summary",), ("Root cause",)]


def test_text_without_any_heading_is_one_block():
    assert sections("Restart the gateway and tell SRE.") == [
        ((), "Restart the gateway and tell SRE.")
    ]


def test_several_content_fields_get_one_top_heading_each():
    fields = {
        "summary": "TTFT rose.",
        "action_items": ["Maya: add an alert", "Ivan: raise the limit"],
        "metrics": {"p99": "900 ms", "errors": None},
        "replicas": 12,
        "notes": None,
        "body": "Timeline:\n09:12 page sent.\n\nFollow-up:\nNone.",
    }
    assert sections("", content_field_names=list(fields), **fields) == [
        (("Summary",), "TTFT rose."),
        (("Action items",), "Maya: add an alert\nIvan: raise the limit"),
        (("Metrics",), "p99: 900 ms"),
        (("Replicas",), "12"),
        (("Body", "Timeline"), "09:12 page sent."),
        (("Body", "Follow-up"), "None."),
    ]


@pytest.mark.parametrize("content", [None, "", [], {}, ["a", {"b": [1, None]}], {"a": {"b": "c"}}])
def test_odd_content_does_not_crash(content: Any):
    parse(content)
    parse_google_drive(page(content), "google_drive/users/a.json")


def test_confluence_metadata():
    parsed = parse(
        "Restart it.",
        author="Maya Chen",
        reviewers=["Ivan Petrov", "Maya Chen"],
        created_at="2026-02-03",
        last_updated="2026-02-05T10:00:00Z",
        status="published",
        labels=["runbook", "kv-cache"],
        owner_team="SRE",
        confidentiality="internal",
        related_pages=["/a", "/b"],
        space="finance",
        original_location="confluence/finance/x.json",
        dataset_noise_document=True,
        _meta={"moved": True},
    )
    assert parsed.container == "eng-platform/runbooks"  # where the file is, not what `space` says
    assert parsed.title == "KV cache thrash"
    assert parsed.author == "Maya Chen"
    assert parsed.people == ("Maya Chen", "Ivan Petrov")
    assert parsed.created_at and parsed.created_at.date().isoformat() == "2026-02-03"
    assert parsed.updated_at and parsed.updated_at.hour == 10
    assert (parsed.status, parsed.labels) == ("published", ("runbook", "kv-cache"))
    assert parsed.fields == {
        "owner_team": "SRE",
        "confidentiality": "internal",
        "related_pages": "/a, /b",
    }
    assert "finance" not in parsed.model_dump_json()


def test_google_drive_metadata():
    record = page(
        "Draft.",
        owner="Priya N",
        collaborators=["Sam"],
        created_at="2026-02-29",  # no such day
        last_modified="2026-03-02",
        tags="pricing",
        team="Finance",
        doc_type="spreadsheet",
        linked_artifacts=["FIN-12"],
        path="google_drive/users/priya.json",
        drive_area="users",
    )
    path = "google_drive/shared_drives/finance-and-legal/burst-pricing.json"
    parsed = parse_google_drive(record, path)
    assert parsed.path == path
    assert parsed.container == "shared_drives/finance-and-legal"
    assert parsed.people == ("Priya N", "Sam")
    assert parsed.created_at is None
    assert parsed.updated_at is not None
    assert parsed.labels == ("pricing",)
    assert parsed.fields == {
        "team": "Finance",
        "doc_type": "spreadsheet",
        "linked_artifacts": "FIN-12",
    }


def test_missing_metadata_is_left_empty():
    parsed = parse("Restart it.", title=None)
    assert parsed.title == "kv-cache-thrash"
    assert parsed.author is None and parsed.people == () and parsed.labels == ()
    assert parsed.created_at is None and parsed.status is None and parsed.fields == {}


def test_title_comes_from_the_named_field():
    parsed = parse(
        "Restart it.", title="old", headline="Cache runbook", title_field_name="headline"
    )
    assert parsed.title == "Cache runbook"
