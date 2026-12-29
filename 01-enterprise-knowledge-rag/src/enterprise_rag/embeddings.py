from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9_]+")

_SEMANTIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("rollback", "revert", "downgrade", "restore", "undo"),
    ("latency", "slow", "timeout", "p95", "p99", "delay"),
    ("outage", "incident", "sev1", "down", "unavailable", "failure"),
    ("secret", "credential", "token", "key", "password", "rotate", "rotation"),
    ("database", "postgres", "sql", "replica", "connection", "pool"),
    ("payment", "checkout", "billing", "stripe", "charge", "refund"),
    ("cache", "redis", "ttl", "hit", "miss", "invalidation"),
    ("auth", "oauth", "jwt", "rbac", "permission", "sso"),
    ("deploy", "release", "canary", "blue", "green", "rollout"),
    ("error", "5xx", "exception", "crash", "spike", "alert"),
    ("backup", "snapshot", "recovery", "rpo", "rto", "disaster"),
    ("scale", "autoscale", "throughput", "traffic", "load", "hpa"),
)

_TOKEN_TO_GROUP: dict[str, int] = {}
for _gid, _words in enumerate(_SEMANTIC_GROUPS):
    for _w in _words:
        _TOKEN_TO_GROUP[_w] = _gid


MIN_TRIGRAM_TOKEN_CHARS = 4


class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def cosine_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    q = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    d = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    similarities: np.ndarray = q @ d.T
    return similarities


class LocalHashEmbeddingProvider:
    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def _hash_slot(self, token: str, salt: str = "") -> tuple[int, float]:
        digest = hashlib.blake2b(f"{salt}:{token}".encode(), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        slot = val % self.dimension
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return slot, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _WORD_RE.findall(text.lower())
            if not tokens:
                continue
            for tok in tokens:
                slot, sign = self._hash_slot(tok, "tok")
                vecs[i, slot] += sign * 1.0
                if len(tok) >= MIN_TRIGRAM_TOKEN_CHARS:
                    for k in range(len(tok) - 2):
                        g_slot, g_sign = self._hash_slot(tok[k : k + 3], "tri")
                        vecs[i, g_slot] += g_sign * 0.25
                gid = _TOKEN_TO_GROUP.get(tok)
                if gid is not None:
                    c_slot, c_sign = self._hash_slot(f"concept_{gid}", "sem")
                    vecs[i, c_slot] += c_sign * 2.2
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.maximum(norms, 1e-12)
        result: np.ndarray = vecs
        return result
