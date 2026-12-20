"""Useful text that the benchmark does not search, kept apart from the document's blocks.

Each original record names its own searchable fields (`content_field_names`), and records of one
source disagree: some calls count `action_items` as text, 6,156 others hold the field but leave
it out. The benchmark's corpus, and so our baseline and the paper's, never saw it there. We keep
it as `extra_blocks`, so that adding it to search can be measured as a change of its own.

Fields are named one by one, so labels left over from building the benchmark cannot slip in.
Slack's `notes` and `summary` are left out because some describe how the thread was generated.
"""

from enterprise_qa.parsing.base import Block, Record, as_text, content_fields, field_heading
from enterprise_qa.schemas import Source

EXTRA_FIELDS: dict[Source, tuple[str, ...]] = {
    "fireflies": (
        "meeting_header", "summary", "topics", "questions", "action_items", "next_steps", "notes",
        "transcript",
    ),
    "github": (
        "commits", "commits_summary", "commit_summary", "commit_summaries", "changed_files",
        "files_changed", "diff_snippets", "ci_checks", "ci_summary", "ci_details",
        "review_comments", "release_notes", "changelog_entry", "merge_outcome", "merge_details",
        "post_merge_tasks", "post_merge_actions", "follow_up_tasks", "rollout_plan",
        "risk_assessment", "testing_summary", "notes", "notes_for_ops", "notes_for_release",
        "notes_for_oncall",
    ),
    "linear": (
        "stakeholders", "acceptance_criteria", "tasks", "milestones", "risks", "metrics",
        "telemetry_metrics", "rollout_plan", "next_steps", "follow_up_tasks", "followups",
        "activity_log", "activity", "notes", "references", "artifacts", "linked_artifacts",
        "attachments",
    ),
    "jira": (
        "steps_to_reproduce", "logs", "investigation_notes", "workaround", "resolution",
        "resolution_status", "follow_up_tasks", "follow_up_actions", "notes", "attachments",
    ),
    "hubspot": (
        "notes_short", "notes_brief", "internal_notes", "timeline", "activity_timeline",
        "recent_activities", "recent_activity", "model_preferences", "latency_targets",
        "throughput_targets", "cost_sensitivity",
    ),
    "google_drive": ("summary", "notes", "notes_to_self", "action_items", "references"),
    "confluence": ("summary", "notes"),
}  # fmt: skip


def extra_blocks(record: Record, source: Source) -> tuple[Block, ...]:
    """One section per named field that is filled but not part of the searchable text."""
    searched = set(content_fields(record))
    return tuple(
        Block(kind="section", text=text, headings=(field_heading(name),))
        for name in EXTRA_FIELDS.get(source, ())
        if name not in searched and (text := as_text(record.get(name)))
    )
