from typing import Any

import pytest

from enterprise_qa.parsing.base import ParsedDocument, missing_words
from enterprise_qa.parsing.tickets import (
    parse_github,
    parse_hubspot,
    parse_jira,
    parse_linear,
)

PATH = "jira/customer-support/SUP-1.json"
PARSERS = [parse_github, parse_hubspot, parse_jira, parse_linear]


def ticket(**fields: Any) -> dict[str, Any]:
    """A record whose content fields are `fields`, in the order given."""
    return {
        "dataset_doc_uuid": "dsid_1",
        "title": "SSE drops",
        "title_field_name": "title",
        "reporter": "Maya Chen",
        "assignee": "Sean Gallagher",
        "content_field_names": list(fields),
        **fields,
    }


def parse(**fields: Any) -> ParsedDocument:
    """Parse a ticket and check that no word of it is lost."""
    record = ticket(**fields)
    parsed = parse_jira(record, PATH)
    assert not missing_words(record, parsed)
    return parsed


def comments(**fields: Any) -> list[tuple[str | None, str | None, str]]:
    blocks = parse(**fields).blocks
    assert {block.kind for block in blocks} == {"comment"}
    return [(block.author, block.at, block.text) for block in blocks]


def sections(**fields: Any) -> list[tuple[tuple[str, ...], str]]:
    blocks = parse(**fields).blocks
    assert {block.kind for block in blocks} == {"section"}
    return [(block.headings, block.text) for block in blocks]


# --- who wrote a comment, and when ---


@pytest.mark.parametrize(
    ("text", "author", "at", "said"),
    [
        (
            "2025-12-02 (Michael Nguyen): Reproduced.",
            "Michael Nguyen",
            "2025-12-02",
            "Reproduced.",
        ),
        (
            "2026-01-20 09:26 PT - Owen Phillips (Support): On it.",
            "Owen Phillips (Support)",
            "2026-01-20 09:26 PT",
            "On it.",
        ),
        (
            "Priya Nair (SRE) 2026-03-13T14:29:00Z: Fixed.",
            "Priya Nair (SRE)",
            "2026-03-13T14:29:00Z",
            "Fixed.",
        ),
        ("**Liam O'Connor:** Looks good.", "Liam O'Connor", None, "Looks good."),
        (
            "Customer (Acme: Ana Ruiz): Still down.",
            "Customer (Acme: Ana Ruiz)",
            None,
            "Still down.",
        ),
        ("Security team: Approved.", "Security team", None, "Approved."),
        ("Merge-bot: Squashed.", "Merge-bot", None, "Squashed."),
        ("2026-03-10 09:17 - Aisha Khan\nNotified.", "Aisha Khan", "2026-03-10 09:17", "Notified."),
    ],
)
def test_comment_header_is_split_into_author_and_time(text, author, at, said):
    assert comments(comments=[text]) == [(author, at, said)]


@pytest.mark.parametrize(
    "text",
    [
        "Design review: agreed to keep the throttle monotonic.",
        "Next steps: ship it.",
        "Looks fine to me, but one thing: the timeout.",
        "We run in Adelaide (ACST +09:30) and it failed late on Mar 5.",
    ],
)
def test_a_topic_or_a_sentence_is_not_an_author(text):
    assert comments(comments=[text]) == [(None, None, text)]


# --- several comments in one text ---


@pytest.mark.parametrize(
    "text",
    [
        "Maya Chen: Can we pin it?\nSean Gallagher: Added a flag.",
        "- Maya Chen: Can we pin it?\n- Sean Gallagher: Added a flag.",
        "Maya Chen: Can we pin it? Sean Gallagher: Added a flag.",
        "Maya Chen: Can we pin it? || Sean Gallagher: Added a flag.",
        "Maya Chen: Can we pin it? | Sean Gallagher: Added a flag.",
        "Maya Chen: Can we pin it? — Sean Gallagher: Added a flag.",
        "Maya Chen: Can we pin it? / Sean Gallagher: Added a flag.",
    ],
)
def test_comments_in_one_text_are_separated(text):
    expected = [("Maya Chen", None, "Can we pin it?"), ("Sean Gallagher", None, "Added a flag.")]
    assert comments(review_comments=text) == expected
    assert comments(review_comments=[text]) == expected


def test_a_bulleted_list_of_teams_is_one_comment_each():
    text = "- Legal (R. Singh): shorten the window.\n- Runtime (A. Alvarez): tag scale events."
    assert [author for author, _, _ in comments(review_feedback=text)] == [
        "Legal (R. Singh)",
        "Runtime (A. Alvarez)",
    ]


def test_labels_inside_a_comment_do_not_start_a_new_one():
    text = "2026-02-07 (Dev Patel): Shared IDs. Trace IDs: a1, b2.\n- Region: us-east"
    assert comments(comments=[text]) == [("Dev Patel", "2026-02-07", text.split(": ", 1)[1])]


# --- logs and lists ---


def test_a_log_with_only_times_stays_one_section():
    log = ["19:25 UTC - Applied fix", "19:40 UTC - Error rate back to normal"]
    assert sections(timeline=log) == [(("Timeline",), "\n".join(log))]


def test_a_call_log_that_names_participants_stays_one_section():
    log = ["2026-01-20: Intro call (AE Priya)", "2026-02-10: Demo (SE Marco)"]
    assert sections(recent_activities=log) == [(("Recent activities",), "\n".join(log))]


def test_a_log_with_writers_becomes_comments():
    log = ["2026-01-10 (Marcus Lin): Kicked off.", "2026-01-16 (Hanae Suzuki): Drafted."]
    assert [author for author, _, _ in comments(activity=log)] == ["Marcus Lin", "Hanae Suzuki"]


# --- headings inside a description ---

LONG = "Requests time out under load. " * 20


def test_a_long_description_is_split_by_its_headings():
    text = f"Intro.\n\nImpact:\n{LONG}\n\n## Plan\n- pin it\n\n**Risks:**\n{LONG}"
    assert [path for path, _ in sections(description=text)] == [
        ("Description",),
        ("Description", "Impact"),
        ("Description", "Plan"),
        ("Description", "Risks"),
    ]


def test_a_heading_cut_inside_a_bracket_is_not_a_heading():
    text = f"Steps:\n{LONG}\n\nA) Preparation:\n{LONG}\n\nValidation (owner: Mei Lin)\n{LONG}"
    headings = [path[-1] for path, _ in sections(description=text)]
    assert "A) Preparation" in headings
    assert not any("owner" in heading for heading in headings)


def test_a_short_description_is_kept_whole():
    text = "Impact:\nSmall.\n\nPlan:\nWait."
    assert sections(description=text) == [(("Description",), text)]


def test_headings_inside_code_are_ignored():
    text = f"Usage:\n{LONG * 2}\n\n```\n# Install\npip install x\n```"
    assert [path for path, _ in sections(description=text)] == [("Description", "Usage")]


def test_a_description_flattened_into_one_paragraph_is_split_at_known_names():
    text = (
        f"{LONG * 4}Rollout plan: 1) canary 2) all. Testing (local): unit tests. One caveat: slow. "
        "Review conversation: Maya Chen: Why now? Sean Gallagher: An incident."
    )
    blocks = parse(description=text).blocks
    assert [(block.headings[-1], block.author) for block in blocks] == [
        ("Description", None),
        ("Rollout plan", None),
        ("Testing (local)", None),
        ("Review conversation", "Maya Chen"),
        ("Review conversation", "Sean Gallagher"),
    ]
    assert blocks[2].text == "unit tests. One caveat: slow."


def test_a_label_below_a_comment_header_stays_in_the_comment():
    text = (
        f"Context:\n{LONG * 2}\n\nActivity / comments:\n"
        "2026-01-24 (Allison Grant)\nTier is present.\n\n"
        "2026-01-27 (Caleb Johnson)\nUpdate:\n- Added panels."
    )
    blocks = parse(description=text).blocks
    assert [(block.author, block.text) for block in blocks[1:]] == [
        ("Allison Grant", "Tier is present."),
        ("Caleb Johnson", "Update:\n- Added panels."),
    ]


# --- metadata ---


def test_jira_metadata():
    record = ticket(description="It broke.") | {
        "project": "customer-support",
        "created_at": "2026-03-10T09:00:00Z",
        "status": "Resolved",
        "labels": ["sse", "eu"],
        "priority": "P1",
        "sla_due_at": "",
        "assignee": "Unassigned",
    }
    parsed = parse_jira(record, PATH)
    assert (parsed.title, parsed.container, parsed.status) == (
        "SSE drops",
        "customer-support",
        "Resolved",
    )
    assert (parsed.author, parsed.people) == ("Maya Chen", ("Maya Chen",))
    assert parsed.created_at is not None and parsed.created_at.year == 2026
    assert (parsed.labels, parsed.fields) == (("sse", "eu"), {"priority": "P1"})


def test_people_and_fields_of_the_other_sources():
    base = ticket(notes="Text.")
    linear = parse_linear(
        base
        | {"team": "engineering", "project": "KV", "creator": "Ana", "reviewers": ["Bo", "Ana"]},
        PATH,
    )
    assert linear.fields["project"] == "KV"
    assert linear.people == ("Ana", "Sean Gallagher", "Bo")
    github = parse_github(base | {"repo": "redwood", "author": "Cy", "state": "merged"}, PATH)
    assert (github.author, github.status) == ("Cy", "merged")
    hubspot = parse_hubspot(
        base | {"company_name": "Acme", "owner": "Di", "stage": "POC", "hq_region": "na"}, PATH
    )
    assert (hubspot.author, hubspot.status) == ("Di", "POC")
    assert hubspot.fields["hq_region"] == "na"  # North America, not "not available"


@pytest.mark.parametrize("parser", PARSERS)
def test_leftovers_of_the_benchmark_are_not_metadata(parser):
    leftovers = {
        "original_location": "LEAK",
        "dataset_noise_document": "LEAK",
        "_meta": {"source": "LEAK"},
        "__notes": "LEAK",
    }
    parsed = parser(ticket(description="Text.") | leftovers, PATH)
    assert "LEAK" not in parsed.model_dump_json()


@pytest.mark.parametrize("parser", PARSERS)
@pytest.mark.parametrize(
    "value", ["", [], {}, None, 7, ["", None], {"a": [1]}, ":", "\n\n", "a:", "## ", "()", "- "]
)
def test_odd_values_do_not_crash(parser, value):
    parser(ticket(comments=value, description=value, timeline=value), PATH)


def test_convo_means_comments_only_in_a_review():
    text = "- Priya Rao: please add a test.\n- Marcus Lee: added, see the last commit."
    assert [c[0] for c in comments(review_convo=text)] == ["Priya Rao", "Marcus Lee"]
    assert len(sections(recent_convo_highlights="Throughput: bursty.\nWorkloads: search.")) == 1
