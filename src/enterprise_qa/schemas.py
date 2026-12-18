"""Data types shared by every pipeline stage. Terms follow GLOSSARY.md."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Source = Literal[
    "slack", "gmail", "linear", "google_drive", "hubspot",
    "fireflies", "github", "jira", "confluence",
]  # fmt: skip
QuestionType = Literal[
    "basic", "semantic", "intra_document_reasoning", "project_related", "constrained",
    "conflicting_info", "completeness", "miscellaneous", "high_level", "info_not_found",
]  # fmt: skip


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: Source
    title: str
    content: str


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    question_id: str
    question_type: QuestionType
    sources: tuple[Source, ...]
    question: str
    gold_doc_ids: tuple[str, ...]  # empty for high_level and info_not_found
    gold_answer: str
    answer_facts: tuple[str, ...]


class Retrieval(BaseModel):
    """Distinct documents retrieved for one question, best first."""

    question_id: str
    doc_ids: list[str]
    latency_ms: float | None = None
