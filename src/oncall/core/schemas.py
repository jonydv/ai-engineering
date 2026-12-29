from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from oncall.core.constants import Role


class Document(BaseModel):
    id: str
    title: str
    content: str
    source: str = "internal"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    id: str
    doc_id: str
    text: str
    index: int
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    retriever: str = "hybrid"


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    quote: str
    score: float = 0.0


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
