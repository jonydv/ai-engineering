from __future__ import annotations

import time

from oncall.llm.client import LLMResponse


class ResponseCache:
    def __init__(self, ttl_s: float = 3600.0, max_size: int = 512) -> None:
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._entries: dict[str, tuple[float, LLMResponse]] = {}

    def get(self, key: str) -> LLMResponse | None:
        entry = self._entries.get(key)
        if entry is None or time.monotonic() - entry[0] > self.ttl_s:
            self._entries.pop(key, None)
            return None
        return entry[1]

    def put(self, key: str, response: LLMResponse) -> None:
        if len(self._entries) >= self.max_size:
            del self._entries[next(iter(self._entries))]
        self._entries[key] = (time.monotonic(), response)
