"""Short examples of every thread shape in the corpus, and the traps that look like speakers."""

import json

import pytest

from enterprise_qa.parsing.base import ParsedDocument, missing_words
from enterprise_qa.parsing.chat import parse_fireflies, parse_gmail, parse_slack


def record(content: dict[str, object], **metadata: object) -> dict[str, object]:
    return {
        "dataset_doc_uuid": "dsid_1",
        "title_field_name": "title",
        "title": "A title",
        "content_field_names": list(content),
        **content,
        **metadata,
    }


def slack(text: object, people: list[str] | None = None, **metadata: object) -> ParsedDocument:
    names = ["ana", "owen", "Priya N.", "deploy-bot"] if people is None else people
    return parse_slack(record({"messages": text}, participants=names, **metadata), "slack/x/1.json")


def gmail(content: dict[str, object], **metadata: object) -> ParsedDocument:
    return parse_gmail(record(content, **metadata), "gmail/ana/1.json")


def call(transcript: str, **content: object) -> ParsedDocument:
    people = {"redwood_owner": "Maya Chen", "customer_attendees": ["Tom Ellis - CTO", "Priya Rao"]}
    fields = {"transcript": transcript, **content}
    return parse_fireflies(record(fields, **people), "fireflies/sales-calls/1.json")


def said(parsed: ParsedDocument) -> list[tuple[str | None, str]]:
    return [(block.author, block.text) for block in parsed.blocks]


# Slack


def test_slack_metadata() -> None:
    parsed = slack(
        "ana: is it down?\nowen: yes",
        channel="incidents",
        first_message_ts="1767225600",
        last_message_ts="1767229200",
        thread_ts="1767225600",
        original_location="slack/sales/1.json",
    )
    assert (parsed.title, parsed.author) == ("A title", "ana")
    assert parsed.people == ("ana", "owen", "Priya N.", "deploy-bot")
    assert parsed.created_at and parsed.created_at.year == 2026
    assert "sales" not in parsed.model_dump_json()


def test_slack_continuation_lines_stay_with_their_message() -> None:
    parsed = slack("ana: two options:\n- roll back\n- wait\n\nowen: roll back")
    assert said(parsed) == [
        ("ana", "two options:\n- roll back\n- wait"),
        ("owen", "roll back"),
    ]


def test_slack_words_before_a_colon_are_not_speakers() -> None:
    text = (
        "ana: config below\n```\nimage: runtime-v3\nreplicas: 4\n```\n"
        "Note: do not merge\nAction items:\n- owen: fix the probe\nowen: ok"
    )
    assert [author for author, _ in said(slack(text))] == ["ana", "owen"]


def test_slack_role_after_a_dash_is_optional() -> None:
    text = "Tom - Eng Manager: one\nCustomer Success - Li: two\nTom: three\nLi: four"
    authors = [a for a, _ in said(slack(text, ["Tom - Eng Manager", "Customer Success - Li"]))]
    assert authors == ["Tom - Eng Manager", "Customer Success - Li", "Tom", "Li"]


def test_slack_bullets_are_messages_only_between_blank_lines() -> None:
    parsed = slack("ana: wheel fails\n\n- owen: no arm64 build\n\n- ana: thanks")
    assert said(parsed) == [("ana", "wheel fails"), ("owen", "no arm64 build"), ("ana", "thanks")]


def test_slack_speaker_spelled_in_other_ways() -> None:
    text = "Ana (SRE): one\nPriya: two\npriya n: three\n`owen`: four\n@owen: five\nnana: six"
    authors = [author for author, _ in said(slack(text))]
    assert authors == ["Ana (SRE)", "Priya", "priya n", "owen", "owen", "nana"]


@pytest.mark.parametrize("gap", ["\n ", "\\n", "\\n\\n", "\n\\", "/n", "\t", "<br>"])
def test_slack_broken_line_breaks(gap: str) -> None:
    parsed = slack(f"ana: first\nowen: second{gap}ana: third")
    assert said(parsed) == [("ana", "first"), ("owen", "second"), ("ana", "third")]


def test_slack_unlisted_bot_and_mentioned_person_are_speakers() -> None:
    text = "ana: @lee can you look?\nlee: on it\nci-bot: build 12 passed\nstatus: green"
    assert said(slack(text))[1:] == [("lee", "on it"), ("ci-bot", "build 12 passed\nstatus: green")]


def test_slack_without_participants_uses_repetition() -> None:
    text = "ana: slow?\n\nbo: yes\n\ncy: why?\n\nbo: cache\n\ncy: ok\n\nana: thanks"
    authors = [author for author, _ in said(slack(text, people=[]))]
    assert authors == ["ana", "bo", "cy", "bo", "cy", "ana"]


def test_slack_emoji_is_not_a_speaker() -> None:
    parsed = slack(":rotating_light: ALERT: pods down\nana: looking\nowen: same")
    assert parsed.blocks[0].author is None
    assert parsed.blocks[0].text.startswith(":rotating_light:")


def test_slack_thread_on_one_line() -> None:
    parsed = slack("ana: ready? owen: yes. Priya N.: go")
    assert said(parsed) == [("ana", "ready?"), ("owen", "yes."), ("Priya N.", "go")]


def test_slack_thread_without_colons() -> None:
    parsed = slack("ana Quick ping\nowen Saw it\nana Thanks")
    assert said(parsed) == [("ana", "Quick ping"), ("owen", "Saw it"), ("ana", "Thanks")]


def test_slack_person_named_in_a_sentence_does_not_split_it() -> None:
    text = "ana: one\nowen: agreed. ana: can you file it?\nana: yes\nowen: thanks"
    assert said(slack(text))[1] == ("owen", "agreed. ana: can you file it?")


def test_slack_one_field_per_speaker() -> None:
    parsed = parse_slack(record({"ana": ["hi", "bye"], "owen": "hello"}), "slack/x/1.json")
    assert said(parsed) == [("ana", "hi"), ("ana", "bye"), ("owen", "hello")]


def test_slack_content_field_is_not_the_person_jen_content() -> None:
    fields = record({"content": "jen_content: hi\nana: hello"}, participants=["jen_content", "ana"])
    parsed = parse_slack(fields, "slack/x/1.json")
    assert said(parsed) == [("jen_content", "hi"), ("ana", "hello")]


@pytest.mark.parametrize("odd", ["", None, 7, [], {}, [None, {"a": [1]}], {"b": {"c": "d"}}, ":::"])
def test_odd_values_do_not_crash(odd: object) -> None:
    for parse, source in (
        (parse_slack, "slack"),
        (parse_gmail, "gmail"),
        (parse_fireflies, "fireflies"),
    ):
        fields = record({"messages": odd}, participants=odd, message_count=odd, recorded_at=odd)
        assert parse(fields, f"{source}/x/1.json").doc_id == "dsid_1"


# Gmail

FIRST = "From: Ana Li <ana@x.com>\nTo: Bo\nDate: Mon, 1 Jun 2026 09:00\nSubject: Quote\n\nHi Bo"
SECOND = "From: Bo <bo@y.com>\nTo: Ana\nCc: Cy\nDate: Tue, 2 Jun 2026 10:00\n\nHi Ana"
SENDERS = ["Ana Li <ana@x.com>", "Bo <bo@y.com>"]


def senders(parsed: ParsedDocument) -> list[str | None]:
    return [block.author for block in parsed.blocks]


def test_gmail_headers_become_author_and_time() -> None:
    parsed = gmail({"messages": [FIRST, SECOND]}, mailbox_owner="ana", deal_id="D-1")
    first = parsed.blocks[0]
    assert (first.author, first.at) == (SENDERS[0], "Mon, 1 Jun 2026 09:00")
    assert first.text == "To: Bo\nSubject: Quote\n\nHi Bo"
    assert parsed.author == SENDERS[0]
    assert parsed.fields["deal_id"] == "D-1"


@pytest.mark.parametrize(
    "thread",
    [
        f"{FIRST}\n\n---\n\n{SECOND}",
        f"--- Message 1/2 ---\n{FIRST}\n\n--- Message 2/2 ---\n{SECOND}",
        f"{FIRST}\n\n-----Original Message-----\n{SECOND}",
        f"{FIRST}\n\nOn Tue, 2 Jun 2026 at 10:00 AM, Bo <bo@y.com> wrote:\nTo: Ana\n\nHi Ana",
        json.dumps([FIRST, SECOND]),
        FIRST.split("\n") + SECOND.split("\n"),
    ],
)
def test_gmail_thread_in_one_value(thread: object) -> None:
    assert senders(gmail({"thread": thread}, message_count=2)) == SENDERS


def test_gmail_quoted_email_stays_in_the_reply() -> None:
    reply = f"{SECOND}\n\nOn Mon, 1 Jun 2026 at 09:00, Ana Li <ana@x.com> wrote:\n> Hi Bo"
    assert senders(gmail({"messages": [FIRST, reply]}, message_count=2)) == SENDERS
    forward = f"{SECOND}\n\n---------- Forwarded message ----------\n{FIRST}"
    assert senders(gmail({"messages": [FIRST, forward]}, message_count=2)) == SENDERS


def test_gmail_headers_kept_in_sibling_fields() -> None:
    parsed = gmail(
        {"message_1_body": "Hi Bo", "message_2_body": "Hi Ana"},
        message_1_from="Ana",
        message_1_date="2026-06-01",
        message_2_from="Bo",
        message_2_date="2026-06-02",
    )
    assert [(b.author, b.at, b.text) for b in parsed.blocks] == [
        ("Ana", "2026-06-01", "Hi Bo"),
        ("Bo", "2026-06-02", "Hi Ana"),
    ]


def test_gmail_second_from_line_is_kept() -> None:
    parsed = gmail({"messages": ["From: Legal <l@x.com>\nFrom: Marta <m@x.com>\nTo: Bo\n\nHi"]})
    assert parsed.blocks[0].author == "Legal <l@x.com>"
    assert "From: Marta" in parsed.blocks[0].text


def test_gmail_notes_become_a_section() -> None:
    parsed = gmail({"messages": [FIRST], "notes": "Waiting for legal"})
    assert parsed.blocks[1].kind == "section"
    assert parsed.blocks[1].headings == ("Notes",)


# Fireflies


@pytest.mark.parametrize(
    "line",
    [
        "[00:12] Tom Ellis: fine",
        "00:12 Tom Ellis: fine",
        "(00:12) Tom Ellis: fine",
        "00:12 - Tom Ellis: fine",
        "Tom Ellis (00:12): fine",
        "[00:12] [00:12] Tom Ellis: fine",
    ],
)
def test_fireflies_turn_formats(line: str) -> None:
    parsed = call(f"[00:00] Maya Chen: hi\n{line}\n[00:20] Priya Rao: good")
    turn = parsed.blocks[1]
    assert (turn.kind, turn.author, turn.at, turn.text) == ("turn", "Tom Ellis", "00:12", "fine")


def test_fireflies_two_times_remark_and_numbered_speaker() -> None:
    parsed = call(
        "[00:01] [00:02:00] Maya: a\n00:05 00:06 Tom: b\n[00:07] (crosstalk) Priya: c\n"
        "[00:08] Speaker 2 - Tom: d\n[00:09] [00:05 pause]"
    )
    assert [(b.author, b.at, b.text) for b in parsed.blocks] == [
        ("Maya", "00:01, 00:02:00", "a"),
        ("Tom", "00:05, 00:06", "b"),
        ("Priya", "00:07", "(crosstalk) c"),
        ("Speaker 2 - Tom", "00:08", "d"),
        (None, "00:09", "[00:05 pause]"),
    ]


def test_fireflies_header_and_closing_notes_are_sections() -> None:
    parsed = call(
        "Date: 2026-01-05\nAttendees: Maya, Tom\n\n[00:00] Maya: hi\n[00:05] Tom: steps:\n- one\n"
        "[00:09] Priya: bye\n\nNotes: quality is medium",
        summary="Intro call",
        action_items=["Maya Chen: send deck", "Tom Ellis: share traces"],
    )
    assert [(b.kind, b.headings) for b in parsed.blocks] == [
        ("section", ()),
        ("turn", ()),
        ("turn", ()),
        ("turn", ()),
        ("section", ()),
        ("section", ("Summary",)),
        ("section", ("Action items",)),
    ]
    assert parsed.blocks[2].text == "steps:\n- one"
    assert parsed.blocks[4].text == "Notes: quality is medium"


def test_fireflies_headings_between_turns_are_not_speakers() -> None:
    parsed = call(
        "[00:00] Maya: hi\n--- Pricing ---\n[00:05] Tom: how much?\n[00:07] HIRING AND PEOPLE:\n"
        "[00:09] Priya: next"
    )
    assert parsed.blocks[1].headings == ("Pricing",)
    assert said(parsed)[2] == (None, "HIRING AND PEOPLE:")


def test_fireflies_without_times_or_with_broken_breaks() -> None:
    untimed = call("Maya Chen: hi\nTom: hello\nNext steps: none\nPriya: bye")
    assert [b.author for b in untimed.blocks] == ["Maya Chen", "Tom", "Priya"]
    broken = call("Header\n\n[00:00] Maya: hi\\n[00:05] Tom: hello\\n[00:09] Priya: bye")
    assert [b.author for b in broken.blocks] == [None, "Maya", "Tom", "Priya"]


def test_no_words_are_lost() -> None:
    thread = record({"messages": "intro\nana: one\n owen: two\nx: y"}, participants=["ana", "owen"])
    assert not missing_words(thread, parse_slack(thread, "slack/x/1.json"))


def test_fireflies_keeps_the_customer() -> None:
    fields = record({"transcript": "Maya: hello"}, customer_company="VelaBio")
    parsed = parse_fireflies(fields, "fireflies/sales-calls/1.json")
    assert parsed.fields["customer_company"] == "VelaBio"
