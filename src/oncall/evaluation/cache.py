from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from oncall.core.constants import ENCODING
from oncall.llm.client import LLMRequest, LLMResponse, OpenAICompatibleLLM

KEY_CHARS = 32


class CachingLLM:
    def __init__(
        self,
        llm: OpenAICompatibleLLM | None,
        directory: Path,
        min_interval_s: float = 0.0,
    ) -> None:
        self._llm = llm
        self._directory = directory
        self._min_interval_s = min_interval_s
        self._last_call = 0.0

    def _path(self, request: LLMRequest) -> Path:
        payload = request.model_dump(mode="json")
        for message in payload["messages"]:
            if not message["tool_calls"]:
                del message["tool_calls"]
        serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        key = hashlib.sha256(serialized.encode(ENCODING)).hexdigest()
        return self._directory / f"{key[:KEY_CHARS]}.json"

    def generate(self, request: LLMRequest) -> LLMResponse:
        path = self._path(request)
        if path.exists():
            return LLMResponse.model_validate_json(path.read_text(encoding=ENCODING))
        if self._llm is None:
            raise CacheMissError(request.model)
        time.sleep(max(0.0, self._last_call + self._min_interval_s - time.monotonic()))
        self._last_call = time.monotonic()
        response = self._llm.generate(request)
        if response.content or response.tool_calls:
            self._directory.mkdir(parents=True, exist_ok=True)
            path.write_text(response.model_dump_json(indent=2), encoding=ENCODING)
        return response


class CacheMissError(LookupError):
    pass
