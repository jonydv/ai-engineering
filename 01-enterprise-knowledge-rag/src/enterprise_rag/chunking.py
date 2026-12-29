from __future__ import annotations

import re
from typing import Protocol

import numpy as np
from ai_shared import Chunk, Document, TokenCounter

from enterprise_rag.constants import ChunkingStrategyName
from enterprise_rag.embeddings import EmbeddingProvider

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SECTION_SPLIT_RE = re.compile(r"\n(?=#{1,3}\s)")
PARAGRAPH_SEPARATOR = "\n\n"
SENTENCE_SEPARATOR = "sentence"
LINE_SEPARATOR = "\n"
RECURSIVE_SEPARATORS = (PARAGRAPH_SEPARATOR, SENTENCE_SEPARATOR, LINE_SEPARATOR)


class ChunkingStrategy(Protocol):
    name: ChunkingStrategyName

    def chunk(self, document: Document) -> list[Chunk]: ...


def _build_chunk(
    document: Document,
    index: int,
    text: str,
    strategy: ChunkingStrategyName,
    counter: TokenCounter,
) -> Chunk:
    return Chunk(
        id=f"{document.id}#c{index}",
        doc_id=document.id,
        text=text,
        index=index,
        token_count=counter.count_text(text),
        metadata={**document.metadata, "title": document.title, "strategy": strategy},
    )


class FixedSizeChunker:
    name = ChunkingStrategyName.FIXED

    def __init__(
        self, chunk_size: int = 120, overlap: int = 20, counter: TokenCounter | None = None
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.counter = counter or TokenCounter()

    def chunk(self, document: Document) -> list[Chunk]:
        words = document.content.split()
        chunks: list[Chunk] = []
        for start in range(0, len(words), self.chunk_size - self.overlap):
            text = " ".join(words[start : start + self.chunk_size])
            chunks.append(_build_chunk(document, len(chunks), text, self.name, self.counter))
            if start + self.chunk_size >= len(words):
                break
        return chunks


class RecursiveMarkdownChunker:
    name = ChunkingStrategyName.RECURSIVE

    def __init__(
        self,
        max_tokens: int = 140,
        overlap_tokens: int = 24,
        counter: TokenCounter | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.counter = counter or TokenCounter()

    def _split_recursive(self, block: str, separators: tuple[str, ...]) -> list[str]:
        if self.counter.count_text(block) <= self.max_tokens or not separators:
            return [block.strip()] if block.strip() else []
        separator, *rest = separators
        units = (
            _SENTENCE_SPLIT_RE.split(block)
            if separator == SENTENCE_SEPARATOR
            else block.split(separator)
        )
        if len(units) == 1:
            return self._split_recursive(block, tuple(rest))
        joiner = PARAGRAPH_SEPARATOR if separator == PARAGRAPH_SEPARATOR else " "
        merged: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for unit in (u.strip() for u in units if u.strip()):
            unit_tokens = self.counter.count_text(unit)
            if current and current_tokens + unit_tokens > self.max_tokens:
                merged.append(joiner.join(current))
                current, current_tokens = [], 0
            if unit_tokens > self.max_tokens:
                merged.extend(self._split_recursive(unit, tuple(rest)))
            else:
                current.append(unit)
                current_tokens += unit_tokens
        if current:
            merged.append(joiner.join(current))
        return merged

    def chunk(self, document: Document) -> list[Chunk]:
        pieces = [
            piece
            for section in _SECTION_SPLIT_RE.split(document.content.strip())
            if section.strip()
            for piece in self._split_recursive(section.strip(), RECURSIVE_SEPARATORS)
        ]
        overlap_words = max(1, self.overlap_tokens // 2)
        chunks: list[Chunk] = []
        previous_tail = ""
        for index, piece in enumerate(pieces):
            text = f"{previous_tail}\n{piece}".strip() if previous_tail else piece
            chunks.append(_build_chunk(document, index, text, self.name, self.counter))
            if self.overlap_tokens > 0:
                previous_tail = " ".join(piece.split()[-overlap_words:])
        return chunks


class SemanticChunker:
    name = ChunkingStrategyName.SEMANTIC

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
        sentences = [
            sentence.strip()
            for line in document.content.splitlines()
            for sentence in _SENTENCE_SPLIT_RE.split(line.strip())
            if sentence.strip()
        ]
        if not sentences:
            return []
        embeddings = self.embedder.embed(sentences)
        groups = [[sentences[0]]]
        group_tokens = self.counter.count_text(sentences[0])
        for index in range(1, len(sentences)):
            similarity = float(np.dot(embeddings[index - 1], embeddings[index]))
            tokens = self.counter.count_text(sentences[index])
            if similarity < self.similarity_threshold or group_tokens + tokens > self.max_tokens:
                groups.append([sentences[index]])
                group_tokens = tokens
            else:
                groups[-1].append(sentences[index])
                group_tokens += tokens
        return [
            _build_chunk(document, index, " ".join(group), self.name, self.counter)
            for index, group in enumerate(groups)
        ]


def get_chunker(strategy: str, embedder: EmbeddingProvider | None = None) -> ChunkingStrategy:
    match ChunkingStrategyName(strategy):
        case ChunkingStrategyName.FIXED:
            return FixedSizeChunker()
        case ChunkingStrategyName.RECURSIVE:
            return RecursiveMarkdownChunker()
        case ChunkingStrategyName.SEMANTIC:
            if embedder is None:
                raise ValueError("SemanticChunker requires an embedder")
            return SemanticChunker(embedder=embedder)
