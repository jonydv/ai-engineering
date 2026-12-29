from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence

from pydantic import BaseModel

from oncall.core.constants import ModelAlias, Role
from oncall.core.schemas import Message
from oncall.core.tokens import TokenCounter
from oncall.gateway.constants import RouteTier

_REPEATED_SPACES_RE = re.compile(r"[ \t]{2,}")
_REPEATED_NEWLINES_RE = re.compile(r"\n{3,}")

LONG_PROMPT_TOKENS = 400
LONG_QUERY_CHARS = 500
LONG_CONTEXT_SCORE = 0.45
KEYWORD_SCORE = 0.25
MAX_KEYWORD_SCORE = 0.6
MULTI_QUESTION_SCORE = 0.2
MULTI_QUESTION_MARKS = 2
FRONTIER_THRESHOLD = 0.45
REPORTED_KEYWORDS = 2
QUESTION_MARK = "?"
SIMPLE_QUERY_REASON = "simple_query"
FORCED_REASON = "routing_disabled"
LONG_CONTEXT_REASON = "long_context"
MULTI_QUESTION_REASON = "multi_question"
COMPLEXITY_KEYWORDS = (
    "architect",
    "design",
    "root cause",
    "trade-off",
    "compare",
    "debug",
    "refactor",
    "security audit",
    "multi-step",
    "incident",
    "sql",
    "migration",
    "prove",
)


class CacheEntry(BaseModel):
    response: str
    model: str
    created_at: float
    prompt_tokens: int
    completion_tokens: int


class ResponseCache:
    def __init__(self, ttl_s: float = 3600.0, max_size: int = 512) -> None:
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._entries: dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def build_key(model: str, messages: Sequence[Message]) -> str:
        payload = json.dumps([model, [m.model_dump(mode="json") for m in messages]])
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        entry = self._entries.get(key)
        if entry is not None and time.time() - entry.created_at <= self.ttl_s:
            self.hits += 1
            return entry
        self._entries.pop(key, None)
        self.misses += 1
        return None

    def put(
        self, key: str, response: str, model: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        if len(self._entries) >= self.max_size:
            del self._entries[next(iter(self._entries))]
        self._entries[key] = CacheEntry(
            response=response,
            model=model,
            created_at=time.time(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


class RouteDecision(BaseModel):
    model: str
    tier: RouteTier
    reason: str
    complexity_score: float


class ModelRouter:
    def __init__(
        self, small_model: str = ModelAlias.SMALL, large_model: str = ModelAlias.LARGE
    ) -> None:
        self.small_model = small_model
        self.large_model = large_model

    def frontier(self, reason: str = FORCED_REASON, score: float = 1.0) -> RouteDecision:
        return RouteDecision(
            model=self.large_model,
            tier=RouteTier.FRONTIER,
            reason=reason,
            complexity_score=round(min(1.0, score), 2),
        )

    def route(self, query: str, *, prompt_tokens: int = 0) -> RouteDecision:
        score = 0.0
        reasons: list[str] = []
        if prompt_tokens > LONG_PROMPT_TOKENS or len(query) > LONG_QUERY_CHARS:
            score += LONG_CONTEXT_SCORE
            reasons.append(LONG_CONTEXT_REASON)
        lowered = query.lower()
        hits = [keyword for keyword in COMPLEXITY_KEYWORDS if keyword in lowered]
        if hits:
            score += min(MAX_KEYWORD_SCORE, KEYWORD_SCORE * len(hits))
            reasons.append(f"keywords:{','.join(hits[:REPORTED_KEYWORDS])}")
        if query.count(QUESTION_MARK) >= MULTI_QUESTION_MARKS:
            score += MULTI_QUESTION_SCORE
            reasons.append(MULTI_QUESTION_REASON)
        if score >= FRONTIER_THRESHOLD:
            return self.frontier(",".join(reasons), score)
        return RouteDecision(
            model=self.small_model,
            tier=RouteTier.SMALL,
            reason=SIMPLE_QUERY_REASON,
            complexity_score=round(score, 2),
        )


class ContextTrimmer:
    def __init__(self, max_history_turns: int = 4, counter: TokenCounter | None = None) -> None:
        self.max_history_turns = max_history_turns
        self.counter = counter or TokenCounter()

    def trim(self, messages: Sequence[Message]) -> tuple[list[Message], int]:
        before_tokens = self.counter.count_messages(messages)
        system_messages = [m for m in messages if m.role == Role.SYSTEM]
        turns = [m for m in messages if m.role != Role.SYSTEM][-self.max_history_turns :]
        cleaned = [
            m.model_copy(update={"content": self._compact(m.content)})
            for m in [*system_messages, *turns]
        ]
        return cleaned, max(0, before_tokens - self.counter.count_messages(cleaned))

    @staticmethod
    def _compact(content: str) -> str:
        compacted = _REPEATED_SPACES_RE.sub(" ", content)
        return _REPEATED_NEWLINES_RE.sub("\n\n", compacted).strip()
