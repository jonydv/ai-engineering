from __future__ import annotations

import re
from typing import Protocol

from oncall.core.schemas import Chunk, Document
from oncall.core.tokens import TokenCounter
from oncall.retrieval.constants import ChunkingStrategyName

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_HEADING_RE = re.compile(r"^#{1,6}\s")
CODE_FENCE = "```"
PARAGRAPH_SEPARATOR = "\n\n"
SENTENCE_SEPARATOR = "sentence"
LINE_SEPARATOR = "\n"
WORD_SEPARATOR = " "
RECURSIVE_SEPARATORS = (PARAGRAPH_SEPARATOR, SENTENCE_SEPARATOR, LINE_SEPARATOR, WORD_SEPARATOR)


class ChunkingStrategy(Protocol):
    name: ChunkingStrategyName

    @property
    def signature(self) -> str: ...

    def chunk(self, document: Document) -> list[Chunk]: ...


def _build_chunk(document: Document, index: int, text: str, counter: TokenCounter) -> Chunk:
    return Chunk(
        id=f"{document.id}#c{index}",
        doc_id=document.id,
        text=text,
        index=index,
        token_count=counter.count_text(text),
        metadata={**document.metadata, "title": document.title, "source": document.source},
    )


def _split_sections(text: str) -> list[str]:
    sections: list[list[str]] = [[]]
    inside_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(CODE_FENCE):
            inside_fence = not inside_fence
        elif not inside_fence and _HEADING_RE.match(line):
            sections.append([])
        sections[-1].append(line)
    return [joined for lines in sections if (joined := "\n".join(lines).strip())]


class FixedSizeChunker:
    name = ChunkingStrategyName.FIXED

    def __init__(
        self, chunk_size: int = 220, overlap: int = 30, counter: TokenCounter | None = None
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.counter = counter or TokenCounter()

    @property
    def signature(self) -> str:
        return f"{self.name}:{self.chunk_size}:{self.overlap}"

    def chunk(self, document: Document) -> list[Chunk]:
        words = document.content.split()
        chunks: list[Chunk] = []
        for start in range(0, len(words), self.chunk_size - self.overlap):
            text = " ".join(words[start : start + self.chunk_size])
            chunks.append(_build_chunk(document, len(chunks), text, self.counter))
            if start + self.chunk_size >= len(words):
                break
        return chunks


class RecursiveMarkdownChunker:
    name = ChunkingStrategyName.RECURSIVE

    def __init__(
        self,
        max_tokens: int = 320,
        overlap_tokens: int = 40,
        counter: TokenCounter | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.counter = counter or TokenCounter()

    @property
    def signature(self) -> str:
        return f"{self.name}:{self.max_tokens}:{self.overlap_tokens}"

    def _split_recursive(self, block: str, separators: tuple[str, ...]) -> list[str]:
        if self.counter.count_text(block) <= self.max_tokens or not separators:
            return [block.strip()] if block.strip() else []
        separator, *rest = separators
        units = (
            _SENTENCE_SPLIT_RE.split(block)
            if separator == SENTENCE_SEPARATOR
            else block.split(separator)
        )
        joiner = WORD_SEPARATOR if separator == SENTENCE_SEPARATOR else separator
        pieces = [
            piece
            for unit in units
            if unit.strip()
            for piece in self._split_recursive(unit, tuple(rest))
        ]
        return self._merge(pieces, joiner)

    def _merge(self, pieces: list[str], joiner: str) -> list[str]:
        merged: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for piece in pieces:
            tokens = self.counter.count_text(piece)
            if current and current_tokens + tokens > self.max_tokens:
                merged.append(joiner.join(current))
                current, current_tokens = [], 0
            current.append(piece)
            current_tokens += tokens
        if current:
            merged.append(joiner.join(current))
        return merged

    def chunk(self, document: Document) -> list[Chunk]:
        sections = [
            piece
            for section in _split_sections(document.content)
            for piece in self._split_recursive(section, RECURSIVE_SEPARATORS)
        ]
        overlap_words = self.overlap_tokens // 2
        chunks: list[Chunk] = []
        previous_tail = ""
        for index, piece in enumerate(self._merge(sections, PARAGRAPH_SEPARATOR)):
            text = f"{previous_tail}\n{piece}".strip()
            chunks.append(_build_chunk(document, index, text, self.counter))
            if overlap_words:
                previous_tail = " ".join(piece.split()[-overlap_words:])
        return chunks


def get_chunker(strategy: str) -> ChunkingStrategy:
    match ChunkingStrategyName(strategy):
        case ChunkingStrategyName.FIXED:
            return FixedSizeChunker()
        case ChunkingStrategyName.RECURSIVE:
            return RecursiveMarkdownChunker()
