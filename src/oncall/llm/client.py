from __future__ import annotations

import json
import time
from collections.abc import Callable
from http import HTTPStatus
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from oncall.core.constants import (
    CHAT_COMPLETIONS_PATH,
    OPENROUTER_FREE_MODEL,
    OPENROUTER_HOST,
    OPENROUTER_TITLE,
    ModelAlias,
    Role,
)
from oncall.core.schemas import Message
from oncall.core.settings import Settings
from oncall.core.tokens import TokenCounter
from oncall.llm.pricing import estimate_cost_usd

DEFAULT_MAX_TOKENS = 512
DEFAULT_FINISH_REASON = "stop"
MOCK_ECHO_CHARS = 160
MISSING_API_KEY_MESSAGE = (
    "LLM_API_KEY is not set. Copy .env.example to .env and configure your provider key."
)


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMRequest(BaseModel):
    messages: list[Message]
    model: str = ModelAlias.SMALL
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    tools: list[ToolDefinition] = Field(default_factory=list)


class LLMResponse(BaseModel):
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str = DEFAULT_FINISH_REASON


class LLMProvider(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...


def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 3)


class DeterministicMockLLM:
    def __init__(
        self,
        handler: Callable[[LLMRequest], str] | None = None,
        counter: TokenCounter | None = None,
        simulated_latency_ms: float = 0.0,
    ) -> None:
        self._handler = handler or self._echo
        self._counter = counter or TokenCounter()
        self._simulated_latency_ms = simulated_latency_ms

    @staticmethod
    def _echo(request: LLMRequest) -> str:
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == Role.USER),
            "",
        )
        return f"[mock:{request.model}] Response grounded in input: {last_user[:MOCK_ECHO_CHARS]}"

    def generate(self, request: LLMRequest) -> LLMResponse:
        started_at = time.perf_counter()
        if self._simulated_latency_ms > 0:
            time.sleep(self._simulated_latency_ms / 1000.0)
        prompt_tokens = self._counter.count_messages(request.messages)
        content = self._handler(request)
        completion_tokens = self._counter.count_text(content)
        return LLMResponse(
            content=content,
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=_elapsed_ms(started_at),
            cost_usd=estimate_cost_usd(request.model, prompt_tokens, completion_tokens),
        )


def _parse_tool_call(raw: dict[str, Any]) -> ToolCallRequest:
    function = raw["function"]
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return ToolCallRequest(id=raw["id"], name=function["name"], arguments=arguments)


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.base_url = (base_url or self.settings.llm_base_url).rstrip("/")
        self.api_key = api_key or self.settings.llm_api_key.get_secret_value()
        self.timeout_s = timeout_s or self.settings.llm_timeout_s

    @property
    def _uses_openrouter(self) -> bool:
        return OPENROUTER_HOST in self.base_url

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._uses_openrouter:
            headers["X-Title"] = OPENROUTER_TITLE
        return headers

    def _resolve_model(self, model: str) -> str:
        if model == ModelAlias.SMALL:
            return self.settings.llm_small_model
        if model == ModelAlias.LARGE:
            return self.settings.llm_large_model or self.settings.llm_small_model
        return model

    def _candidate_models(self, model: str) -> list[str]:
        if self._uses_openrouter and model != OPENROUTER_FREE_MODEL:
            return [model, OPENROUTER_FREE_MODEL]
        return [model]

    def _post(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        url = f"{self.base_url}{CHAT_COMPLETIONS_PATH}"
        *preferred, last = self._candidate_models(model)
        with httpx.Client(timeout=self.timeout_s, headers=self._headers()) as client:
            for candidate in preferred:
                response = client.post(url, json={**payload, "model": candidate})
                if response.status_code != HTTPStatus.TOO_MANY_REQUESTS:
                    break
            else:
                response = client.post(url, json={**payload, "model": last})
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data

    def generate(self, request: LLMRequest) -> LLMResponse:
        model = self._resolve_model(request.model)
        payload: dict[str, Any] = {
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": tool.model_dump()} for tool in request.tools
            ]
        started_at = time.perf_counter()
        data = self._post(payload, model)
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        return LLMResponse(
            content=message.get("content") or "",
            model=data.get("model", model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_tokens,
            latency_ms=_elapsed_ms(started_at),
            cost_usd=estimate_cost_usd(
                request.model, prompt_tokens, completion_tokens, cached_tokens
            ),
            tool_calls=[_parse_tool_call(raw) for raw in message.get("tool_calls") or []],
            finish_reason=choice.get("finish_reason") or DEFAULT_FINISH_REASON,
        )


def get_live_llm(settings: Settings | None = None) -> OpenAICompatibleLLM:
    resolved = settings or Settings()
    if not resolved.llm_api_key.get_secret_value().strip():
        raise RuntimeError(MISSING_API_KEY_MESSAGE)
    return OpenAICompatibleLLM(settings=resolved)
