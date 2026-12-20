import json

from enterprise_qa.originals import Original
from enterprise_qa.parsing.run import parse


def call(*searched: str) -> Original:
    record = {
        "title": "VelaBio kickoff",
        "transcript": "Maya: pricing is next.",
        "action_items": ["Maya Chen - Share pricing sheet - due 2026-03-12"],
        "original_location": "fireflies/misc/1.json",
        "title_field_name": "title",
        "content_field_names": list(searched),
        "dataset_doc_uuid": "dsid_1",
    }
    path = "fireflies/sales-calls/1.json"
    return Original(doc_id="dsid_1", source="fireflies", path=path, raw=json.dumps(record))


def test_unsearched_action_items_are_kept_apart_from_the_text():
    doc = parse(call("transcript"))
    assert "pricing sheet" not in doc.text
    assert [(b.headings, b.text) for b in doc.extra_blocks] == [
        (("Action items",), "Maya Chen - Share pricing sheet - due 2026-03-12")
    ]


def test_searched_action_items_are_not_repeated_as_extras():
    doc = parse(call("action_items", "transcript"))
    assert "pricing sheet" in doc.text
    assert doc.extra_blocks == ()
