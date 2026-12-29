from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from oncall.core.schemas import Message

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4
REPLY_PRIMING_TOKENS = 2
MIN_CLIPPED_DOC_TOKENS = 16


class TokenCounter:
    def count_text(self, text: str) -> int:
        total = 0
        for piece in _TOKEN_RE.findall(text):
            if piece.isalnum():
                total += max(1, (len(piece) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)
            else:
                total += 1
        return total

    def count_messages(self, messages: Sequence[Message]) -> int:
        return REPLY_PRIMING_TOKENS + sum(
            MESSAGE_OVERHEAD_TOKENS + self.count_text(m.content) + self.count_text(m.role)
            for m in messages
        )

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        if self.count_text(text) <= max_tokens:
            return text
        kept: list[str] = []
        used = 0
        for word in text.split():
            cost = self.count_text(word)
            if used + cost > max_tokens:
                break
            kept.append(word)
            used += cost
        return " ".join(kept)


class ContextBudget(BaseModel):
    max_context_tokens: int = 8192
    max_output_tokens: int = 1024
    system_reserve_tokens: int = 512
    history_reserve_tokens: int = 1024
    safety_margin_tokens: int = 128

    @property
    def max_input_tokens(self) -> int:
        return max(0, self.max_context_tokens - self.max_output_tokens - self.safety_margin_tokens)


class ContextPackingResult(BaseModel):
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
    def __init__(
        self, budget: ContextBudget | None = None, counter: TokenCounter | None = None
    ) -> None:
        self.budget = budget or ContextBudget()
        self.counter = counter or TokenCounter()

    def _pack_history(self, history: Sequence[Message], cap: int) -> tuple[list[Message], int]:
        kept: list[Message] = []
        used = 0
        for message in reversed(history):
            cost = self.counter.count_text(message.content) + MESSAGE_OVERHEAD_TOKENS
            if used + cost > cap:
                break
            kept.append(message)
            used += cost
        return kept[::-1], used

    def _pack_docs(self, docs: Sequence[str], cap: int) -> tuple[list[str], int, bool]:
        kept: list[str] = []
        used = 0
        for doc in docs:
            cost = self.counter.count_text(doc)
            if used + cost <= cap:
                kept.append(doc)
                used += cost
                continue
            if not kept and cap >= MIN_CLIPPED_DOC_TOKENS:
                clipped = self.counter.truncate_to_tokens(doc, cap)
                kept.append(clipped)
                used += self.counter.count_text(clipped)
            return kept, used, True
        return kept, used, False

    def pack(
        self,
        *,
        system_prompt: str,
        user_question: str,
        history: Sequence[Message] = (),
        retrieved_docs: Sequence[str] = (),
    ) -> ContextPackingResult:
        system_tokens = self.counter.count_text(system_prompt)
        question_tokens = self.counter.count_text(user_question)
        input_limit = self.budget.max_input_tokens
        available = max(0, input_limit - system_tokens - question_tokens)

        history_cap = min(self.budget.history_reserve_tokens, available)
        kept_history, history_tokens = self._pack_history(history, history_cap)
        kept_docs, doc_tokens, docs_truncated = self._pack_docs(
            retrieved_docs, max(0, available - history_tokens)
        )
        dropped_history = len(history) - len(kept_history)
        total_input = system_tokens + history_tokens + doc_tokens + question_tokens
        return ContextPackingResult(
            system_tokens=system_tokens,
            history_tokens=history_tokens,
            context_tokens=doc_tokens,
            question_tokens=question_tokens,
            output_reserve_tokens=self.budget.max_output_tokens,
            total_input_tokens=total_input,
            remaining_tokens=max(0, input_limit - total_input),
            kept_history=kept_history,
            kept_docs=kept_docs,
            dropped_history_count=dropped_history,
            dropped_doc_count=len(retrieved_docs) - len(kept_docs),
            truncated=docs_truncated or dropped_history > 0,
        )
