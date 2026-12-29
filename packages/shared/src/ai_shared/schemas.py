from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Canonical enterprise knowledge document."""

    id: str
    title: str
    content: str
    source: str = "internal"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Searchable passage produced by a chunking strategy."""

    id: str
    doc_id: str
    text: str
    index: int
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    """Chunk paired with a retrieval/reranking score and origin."""

    chunk: Chunk
    score: float
    retriever: str = "hybrid"


class Citation(BaseModel):
    """Verifiable citation pointing back to a retrieved chunk."""

    doc_id: str
    chunk_id: str
    quote: str
    score: float = 0.0


class Message(BaseModel):
    """Chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None
