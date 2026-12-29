from __future__ import annotations

import re
from typing import Protocol

import numpy as np
from ai_shared import Chunk, Document, TokenCounter

from enterprise_rag.embeddings import EmbeddingProvider

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingStrategy(Protocol):
    name: str

    def chunk(self, document: Document) -> list[Chunk]: ...


class FixedSizeChunker:
    """Splits text into fixed token windows with configurable overlap."""

    name = "fixed"

    def __init__(self, chunk_size: int = 120, overlap: int = 20, counter: TokenCounter | None = None) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.counter = counter or TokenCounter()

    def chunk(self, document: Document) -> list[Chunk]:
        words = document.content.split()
        if not words:
            return []
        step = max(1, self.chunk_size - self.overlap)
        chunks: list[Chunk] = []
        idx = 0
        start = 0
        while start < len(words):
            window_words = words[start : start + self.chunk_size]
            text = " ".join(window_words).strip()
            if text:
                chunks.append(
                    Chunk(
                        id=f"{document.id}#c{idx}",
                        doc_id=document.id,
                        text=text,
                        index=idx,
                        token_count=self.counter.count_text(text),
                        metadata={**document.metadata, "title": document.title, "strategy": self.name},
                    )
                )
                idx += 1
            if start + self.chunk_size >= len(words):
                break
            start += step
        return chunks


class RecursiveMarkdownChunker:
    """Splits hierarchically on Markdown sections, paragraphs, then sentences with overlap."""

    name = "recursive"

    def __init__(self, max_tokens: int = 140, overlap_tokens: int = 24, counter: TokenCounter | None = None) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.counter = counter or TokenCounter()

    def _split_sections(self, text: str) -> list[str]:
        parts = re.split(r"\n(?=#{1,3}\s)", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _split_recursive(self, block: str, separators: tuple[str, ...]) -> list[str]:
        if self.counter.count_text(block) <= self.max_tokens or not separators:
            return [block.strip()] if block.strip() else []
        sep = separators[0]
        units = block.split(sep) if sep != "sentence" else _SENTENCE_SPLIT_RE.split(block)
        if len(units) == 1:
            return self._split_recursive(block, separators[1:])
        merged: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for unit in units:
            u = unit.strip()
            if not u:
                continue
            utok = self.counter.count_text(u)
            if current and current_tokens + utok > self.max_tokens:
                merged.append("\n\n".join(current) if sep == "\n\n" else " ".join(current))
                current = []
                current_tokens = 0
            if utok > self.max_tokens:
                merged.extend(self._split_recursive(u, separators[1:]))
            else:
                current.append(u)
                current_tokens += utok
        if current:
            merged.append("\n\n".join(current) if sep == "\n\n" else " ".join(current))
        return merged

    def chunk(self, document: Document) -> list[Chunk]:
        pieces: list[str] = []
        for section in self._split_sections(document.content):
            pieces.extend(self._split_recursive(section, ("\n\n", "sentence", "\n")))

        chunks: list[Chunk] = []
        prev_tail = ""
        for idx, piece in enumerate(pieces):
            text = f"{prev_tail}\n{piece}".strip() if (prev_tail and idx > 0) else piece
            chunks.append(
                Chunk(
                    id=f"{document.id}#c{idx}",
                    doc_id=document.id,
                    text=text,
                    index=idx,
                    token_count=self.counter.count_text(text),
                    metadata={**document.metadata, "title": document.title, "strategy": self.name},
                )
            )
            if self.overlap_tokens > 0:
                tail_words = piece.split()[-max(1, self.overlap_tokens // 2) :]
                prev_tail = " ".join(tail_words)
        return chunks


class SemanticChunker:
    """Groups adjacent sentences until embedding similarity drops below a topic-shift threshold."""

    name = "semantic"

    def __init__(
        self,
        embedder: EmbeddingProvider,
        similarity_threshold: float = 0.22,
        max_tokens: int = 160,
        counter: TokenCounter | None = None,
    ) -> None:
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.max_tokens = max_tokens
        self.counter = counter or TokenCounter()

    def chunk(self, document: Document) -> list[Chunk]:
        raw_lines = [line.strip() for line in document.content.splitlines() if line.strip()]
        sentences: list[str] = []
        for line in raw_lines:
            sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip())
        if not sentences:
            return []
        if len(sentences) == 1:
            return [
                Chunk(
                    id=f"{document.id}#c0",
                    doc_id=document.id,
                    text=sentences[0],
                    index=0,
                    token_count=self.counter.count_text(sentences[0]),
                    metadata={**document.metadata, "title": document.title, "strategy": self.name},
                )
            ]

        embs = self.embedder.embed(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        group_tokens = self.counter.count_text(sentences[0])

        for i in range(1, len(sentences)):
            sim = float(np.dot(embs[i - 1], embs[i]))
            s_tokens = self.counter.count_text(sentences[i])
            if sim < self.similarity_threshold or group_tokens + s_tokens > self.max_tokens:
                groups.append([sentences[i]])
                group_tokens = s_tokens
            else:
                groups[-1].append(sentences[i])
                group_tokens += s_tokens

        return [
            Chunk(
                id=f"{document.id}#c{idx}",
                doc_id=document.id,
                text=" ".join(group),
                index=idx,
                token_count=self.counter.count_text(" ".join(group)),
                metadata={**document.metadata, "title": document.title, "strategy": self.name},
            )
            for idx, group in enumerate(groups)
        ]


def get_chunker(strategy: str, embedder: EmbeddingProvider | None = None) -> ChunkingStrategy:
    if strategy == "fixed":
        return FixedSizeChunker()
    if strategy == "recursive":
        return RecursiveMarkdownChunker()
    if strategy == "semantic":
        if embedder is None:
            raise ValueError("SemanticChunker requires an embedder")
        return SemanticChunker(embedder=embedder)
    raise ValueError(f"Unknown chunking strategy: {strategy}")
