from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from collections.abc import Sequence

import numpy as np
from ai_shared import Message, TokenCounter
from pydantic import BaseModel

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _quick_embed(text: str, dim: int = 96) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _WORD_RE.findall(text.lower()):
        digest = hashlib.blake2b(tok.encode(), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        vec[val % dim] += 1.0 if ((val >> 32) & 1) == 0 else -1.0
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


class CacheEntry(BaseModel):
    key: str
    query: str
    response: str
    model: str
    created_at: float
    prompt_tokens: int
    completion_tokens: int


class SemanticCache:
    """Exact + cosine-similarity prompt cache (C in C-R-T-B optimization)."""

    def __init__(self, similarity_threshold: float = 0.90, ttl_s: float = 3600.0, max_size: int = 512) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._entries: dict[str, tuple[CacheEntry, np.ndarray]] = {}
        self.hits = 0
        self.misses = 0

    def _exact_key(self, text: str) -> str:
        normalized = " ".join(text.lower().split())
        return hashlib.sha256(normalized.encode()).hexdigest()[:24]

    def get(self, query: str) -> CacheEntry | None:
        now = time.time()
        key = self._exact_key(query)
        if key in self._entries:
            entry, _ = self._entries[key]
            if now - entry.created_at <= self.ttl_s:
                self.hits += 1
                return entry
            del self._entries[key]

        if not self._entries:
            self.misses += 1
            return None

        q_vec = _quick_embed(query)
        best_sim = -1.0
        best_entry: CacheEntry | None = None
        for entry, vec in list(self._entries.values()):
            if now - entry.created_at > self.ttl_s:
                del self._entries[entry.key]
                continue
            sim = float(np.dot(q_vec, vec))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.similarity_threshold:
            self.hits += 1
            return best_entry
        self.misses += 1
        return None

    def put(self, query: str, response: str, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        if len(self._entries) >= self.max_size:
            oldest_key = next(iter(self._entries))
            del self._entries[oldest_key]
        key = self._exact_key(query)
        entry = CacheEntry(
            key=key,
            query=query,
            response=response,
            model=model,
            created_at=time.time(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        self._entries[key] = (entry, _quick_embed(query))


class RouteDecision(BaseModel):
    model: str
    tier: str  # "small" | "frontier"
    reason: str
    complexity_score: float


_COMPLEXITY_KEYWORDS = (
    "architect", "design", "root cause", "trade-off", "compare", "debug", "refactor",
    "security audit", "multi-step", "incident", "sql", "migration", "prove",
)


class ModelRouter:
    """Routes easy requests to small/fast models and complex ones to frontier models (R in C-R-T-B)."""

    def __init__(self, small_model: str = "small-fast", large_model: str = "frontier-reasoning") -> None:
        self.small_model = small_model
        self.large_model = large_model

    def route(self, query: str, *, prompt_tokens: int = 0) -> RouteDecision:
        q = query.lower()
        score = 0.0
        reasons: list[str] = []
        if prompt_tokens > 400 or len(query) > 500:
            score += 0.45
            reasons.append("long_context")
        hits = [kw for kw in _COMPLEXITY_KEYWORDS if kw in q]
        if hits:
            score += min(0.6, 0.25 * len(hits))
            reasons.append(f"keywords:{','.join(hits[:2])}")
        if query.count("?") >= 2:
            score += 0.2
            reasons.append("multi_question")

        if score >= 0.45:
            return RouteDecision(
                model=self.large_model,
                tier="frontier",
                reason=",".join(reasons),
                complexity_score=round(min(1.0, score), 2),
            )
        return RouteDecision(
            model=self.small_model,
            tier="small",
            reason="simple_query",
            complexity_score=round(score, 2),
        )


class ContextTrimmer:
    """Trims boilerplate whitespace and limits history window before calling the LLM (T in C-R-T-B)."""

    def __init__(self, max_history_turns: int = 4, counter: TokenCounter | None = None) -> None:
        self.max_history_turns = max_history_turns
        self.counter = counter or TokenCounter()

    def trim(self, messages: Sequence[Message]) -> tuple[list[Message], int]:
        before_tokens = self.counter.count_messages(messages)
        system_msgs = [m for m in messages if m.role == "system"]
        non_system = [m for m in messages if m.role != "system"]
        kept_turns = non_system[-self.max_history_turns :]

        cleaned: list[Message] = []
        for m in [*system_msgs, *kept_turns]:
            compact = re.sub(r"[ \t]{2,}", " ", m.content)
            compact = re.sub(r"\n{3,}", "\n\n", compact).strip()
            cleaned.append(m.model_copy(update={"content": compact}))

        after_tokens = self.counter.count_messages(cleaned)
        return cleaned, max(0, before_tokens - after_tokens)


class BatchJob(BaseModel):
    job_id: str
    query: str
    enqueued_at: float


class AsyncBatchQueue:
    """Micro-batching queue for non-urgent offline jobs (B in C-R-T-B; e.g., 50% batch API discount)."""

    def __init__(self, max_batch_size: int = 16, discount_factor: float = 0.5) -> None:
        self.max_batch_size = max_batch_size
        self.discount_factor = discount_factor
        self._queue: deque[BatchJob] = deque()

    def enqueue(self, job_id: str, query: str) -> int:
        self._queue.append(BatchJob(job_id=job_id, query=query, enqueued_at=time.time()))
        return len(self._queue)

    def flush(self) -> list[BatchJob]:
        batch: list[BatchJob] = []
        while self._queue and len(batch) < self.max_batch_size:
            batch.append(self._queue.popleft())
        return batch

    @property
    def pending_count(self) -> int:
        return len(self._queue)
