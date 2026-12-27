"""Typed view of config.toml. Relative paths resolve against the repository root."""

import tomllib
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


class Paths(BaseModel):
    raw: Path
    cache: Path
    eval_sets: Path
    baselines: Path

    def model_post_init(self, _context: object) -> None:
        self.raw = ROOT / self.raw
        self.cache = ROOT / self.cache
        self.eval_sets = ROOT / self.eval_sets
        self.baselines = ROOT / self.baselines

    @property
    def documents(self) -> Path:
        return self.raw / "documents.parquet"

    @property
    def questions(self) -> Path:
        return self.raw / "questions.parquet"

    @property
    def archive(self) -> Path:
        return self.raw / "repo-1c78f18.tar.gz"

    @property
    def originals(self) -> Path:
        return self.raw / "originals.parquet"

    @property
    def parsed(self) -> Path:
        return self.cache / "parsed" / "documents.parquet"


class Spend(BaseModel):
    ledger: Path
    caps_usd: dict[str, float]

    def model_post_init(self, _context: object) -> None:
        self.ledger = ROOT / self.ledger


class Split(BaseModel):
    seed: int
    dev: int
    test: int
    subset_docs: int
    hidden_evidence: int


class Bm25(BaseModel):
    url: str
    index: str


class Chunking(BaseModel):
    model: str
    query_prefix: str


class Embedding(BaseModel):
    model: str  # a key of embed_eval.MODELS


class Postgres(BaseModel):
    url: str


class AclRules(BaseModel):
    """Which containers are open to everyone; see acl.py for the rules that use them."""

    enabled: bool = False  # when off, the app refuses a request that names a user
    filtered_ef_search: int = 1600  # ef_search for k-NN with a user's filter (D33, E36)
    exact_below: int = 20_000  # exact filtered k-NN below this many permitted chunks (E48)
    private_slack_channels: list[str] = []
    private_repos: list[str] = []
    public_drives: list[str] = []
    public_call_folders: list[str] = []
    company_domain: str = "redwood"


class Answering(BaseModel):
    model: str
    effort: str
    top_k: int  # whole documents, Phase 0
    context_tokens: int = 5_000  # chunk context, Phase 3 (DECISIONS Minor)
    max_output_tokens: int


class Retrieval(BaseModel):
    """The served stack's two D34 settings; the defaults are the stack before D34."""

    rewrite: bool = False  # Claude Haiku writes extra search queries (rewrite.py)
    rerank_depth: int = 100  # fused chunks the reranker reads


class Tracing(BaseModel):
    """OpenTelemetry traces to Langfuse Cloud over OTLP (tracing.py, docs/observability.md)."""

    enabled: bool = False  # off: no provider, no exporter, spans are no-ops
    exporter: Literal["langfuse"] = "langfuse"
    host: str = "https://cloud.langfuse.com"  # EU; LANGFUSE_HOST in .env overrides it
    service_name: str = "enterprise-qa"
    sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)  # of new traces, by trace id
    # qa: the question and the final answer text; all: also prompts (with the context chunks),
    # S2's note, both drafts and the quotes
    content: Literal["none", "qa", "all"] = "qa"
    # "all" for a request that names a user too; off, those stay at "qa", since a trace store
    # has no per-document access rules and a prompt holds that user's permitted chunks
    all_with_user: bool = False


class Judging(BaseModel):
    candidates: list[str]


class Price(BaseModel):
    """US dollars per million tokens, not batched."""

    provider: str
    input: float
    output: float
    batch_discount: float = 0.5

    def usd(self, input_tokens: int, output_tokens: int, batch: bool = False) -> float:
        full = (input_tokens * self.input + output_tokens * self.output) / 1_000_000
        return full * self.batch_discount if batch else full


class Config(BaseModel):
    paths: Paths
    spend: Spend
    split: Split
    bm25: Bm25
    chunking: Chunking
    embedding: Embedding
    postgres: Postgres
    acl: AclRules = AclRules()
    answering: Answering
    retrieval: Retrieval = Retrieval()
    tracing: Tracing = Tracing()
    judging: Judging
    prices: dict[str, Price]


@cache
def load_config() -> Config:
    return Config.model_validate(tomllib.loads((ROOT / "config.toml").read_text()))
