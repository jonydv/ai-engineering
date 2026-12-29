from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from ai_shared.schemas import Message

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter:
    """Counts tokens using tiktoken when installed, else a deterministic subword approximation.

    Using a real tokenizer (e.g. cl100k_base) avoids silent context-window overflows caused by
    naive character/word heuristics (especially on code, JSON, and non-English text).
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self._encoding = None
        try:
            import tiktoken  # type: ignore[import-not-found]

            try:
                self._encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                self._encoding = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            self._encoding = None

    @property
    def backend(self) -> str:
        return "tiktoken" if self._encoding is not None else "regex-approx"

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        # Split punctuation and approximate long words into ~4-char subword tokens.
        total = 0
        for piece in _TOKEN_RE.findall(text):
            total += max(1, (len(piece) + 3) // 4) if piece.isalnum() else 1
        return total

    def count_messages(self, messages: Sequence[Message]) -> int:
        # Mirrors standard chat framing overhead (~4 tokens per message + 2 priming tokens).
        return sum(4 + self.count_text(m.content) + self.count_text(m.role) for m in messages) + 2

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        if self._encoding is not None:
            ids = self._encoding.encode(text)
            if len(ids) <= max_tokens:
                return text
            return self._encoding.decode(ids[:max_tokens])
        if self.count_text(text) <= max_tokens:
            return text
        words = text.split()
        kept: list[str] = []
        used = 0
        for word in words:
            cost = self.count_text(word)
            if used + cost > max_tokens:
                break
            kept.append(word)
            used += cost
        return " ".join(kept)


class ContextBudget(BaseModel):
    """Explicit allocation of a fixed LLM context window."""

    max_context_tokens: int = 8192
    max_output_tokens: int = 1024
    system_reserve_tokens: int = 512
    history_reserve_tokens: int = 1024
    safety_margin_tokens: int = 128

    @property
    def max_input_tokens(self) -> int:
        return max(0, self.max_context_tokens - self.max_output_tokens - self.safety_margin_tokens)


class ContextPackingResult(BaseModel):
    """Audit trail showing how each context window slot was populated."""

    system_tokens: int
    history_tokens: int
    context_tokens: int
    question_tokens: int
    output_reserve_tokens: int
    total_input_tokens: int
    remaining_tokens: int
    kept_history: list[Message] = Field(default_factory=list)
    kept_docs: list[str] = Field(default_factory=list)
    dropped_history_count: int = 0
    dropped_doc_count: int = 0
    truncated: bool = False


class ContextBudgetManager:
    """Packs system prompt, history, retrieved chunks, and user query within a strict token limit.

    Never truncates the system prompt or the current user question unless individually impossible;
    evicts oldest conversation turns first and lowest-ranked retrieved passages next.
    """

    def __init__(self, budget: ContextBudget | None = None, counter: TokenCounter | None = None) -> None:
        self.budget = budget or ContextBudget()
        self.counter = counter or TokenCounter()

    def pack(
        self,
        *,
        system_prompt: str,
        user_question: str,
        history: Sequence[Message] = (),
        retrieved_docs: Sequence[str] = (),
    ) -> ContextPackingResult:
        sys_tokens = self.counter.count_text(system_prompt)
        q_tokens = self.counter.count_text(user_question)
        input_limit = self.budget.max_input_tokens

        available_after_core = max(0, input_limit - sys_tokens - q_tokens)

        # 1. Pack most recent history turns up to history_reserve_tokens (and remaining window).
        history_cap = min(self.budget.history_reserve_tokens, available_after_core)
        kept_history_rev: list[Message] = []
        used_history = 0
        for msg in reversed(history):
            msg_tokens = self.counter.count_text(msg.content) + 4
            if used_history + msg_tokens > history_cap:
                break
            kept_history_rev.append(msg)
            used_history += msg_tokens
        kept_history = list(reversed(kept_history_rev))
        dropped_history = len(history) - len(kept_history)

        # 2. Fill remaining input budget with highest-ranked retrieved passages.
        docs_cap = max(0, available_after_core - used_history)
        kept_docs: list[str] = []
        used_docs = 0
        truncated = dropped_history > 0
        for doc in retrieved_docs:
            doc_tokens = self.counter.count_text(doc)
            if used_docs + doc_tokens <= docs_cap:
                kept_docs.append(doc)
                used_docs += doc_tokens
            elif not kept_docs and docs_cap >= 16:
                clipped = self.counter.truncate_to_tokens(doc, docs_cap)
                kept_docs.append(clipped)
                used_docs += self.counter.count_text(clipped)
                truncated = True
                break
            else:
                truncated = True
                break
        dropped_docs = len(retrieved_docs) - len(kept_docs)

        total_input = sys_tokens + used_history + used_docs + q_tokens
        return ContextPackingResult(
            system_tokens=sys_tokens,
            history_tokens=used_history,
            context_tokens=used_docs,
            question_tokens=q_tokens,
            output_reserve_tokens=self.budget.max_output_tokens,
            total_input_tokens=total_input,
            remaining_tokens=max(0, input_limit - total_input),
            kept_history=kept_history,
            kept_docs=kept_docs,
            dropped_history_count=dropped_history,
            dropped_doc_count=dropped_docs,
            truncated=truncated,
        )
