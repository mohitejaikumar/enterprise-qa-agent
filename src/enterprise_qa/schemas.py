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


class ContextChunk(BaseModel):
    """One passage shown to the answering model. Phase 0 shows whole documents."""

    chunk_id: str
    doc_id: str
    title: str
    text: str


class Citation(BaseModel):
    chunk_id: str
    quote: str | None = None  # the Phase 0 baseline cites chunks without quotes


class Sentence(BaseModel):
    text: str  # without citation markers
    citations: list[Citation] = []


class Answer(BaseModel):
    """One generated answer with the exact context the model saw, so it can be judged alone."""

    question_id: str
    sentences: list[Sentence]
    abstained: bool  # the model said the context does not hold the answer
    context: list[ContextChunk]
    model: str
    input_tokens: int
    output_tokens: int
    usd: float
    latency_ms: float
    raw: str = ""  # the reply before parsing

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)
