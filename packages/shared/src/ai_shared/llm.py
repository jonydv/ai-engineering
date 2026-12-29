from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from ai_shared.pricing import estimate_cost_usd
from ai_shared.schemas import Message
from ai_shared.tokens import TokenCounter

load_dotenv()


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
    model: str = "small-fast"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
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
    finish_reason: str = "stop"


class LLMProvider(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...


class DeterministicMockLLM:
    """Zero-cost deterministic provider for CI, offline demos, and reproducible evals."""

    def __init__(
        self,
        handler: Callable[[LLMRequest], str] | None = None,
        counter: TokenCounter | None = None,
        simulated_latency_ms: float = 0.0,
    ) -> None:
        self._handler = handler
        self._counter = counter or TokenCounter()
        self._simulated_latency_ms = simulated_latency_ms

    def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        if self._simulated_latency_ms > 0:
            time.sleep(self._simulated_latency_ms / 1000.0)
        prompt_tokens = self._counter.count_messages(request.messages)
        if self._handler is not None:
            content = self._handler(request)
        else:
            last_user = next(
                (m.content for m in reversed(request.messages) if m.role == "user"),
                "",
            )
            content = f"[mock:{request.model}] Response grounded in input: {last_user[:160]}"
        completion_tokens = self._counter.count_text(content)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return LLMResponse(
            content=content,
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(request.model, prompt_tokens, completion_tokens),
        )


class OpenAICompatibleLLM:
    """Minimal provider-agnostic client compatible with OpenAI, Ollama, vLLM, and LiteLLM."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.timeout_s = timeout_s

    def generate(self, request: LLMRequest) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if "openrouter.ai" in self.base_url:
            headers["HTTP-Referer"] = "https://github.com/ai-engineering-enterprise-portfolio"
            headers["X-Title"] = "AI Engineering Enterprise Portfolio"
        model_name = request.model
        if model_name == "small-fast":
            model_name = os.getenv("LLM_SMALL_MODEL", "openrouter/auto")
        elif model_name == "frontier-reasoning":
            model_name = os.getenv("LLM_LARGE_MODEL", os.getenv("LLM_SMALL_MODEL", "openrouter/auto"))
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": t.model_dump(),
                }
                for t in request.tools
            ]
        t0 = time.perf_counter()
        models_to_try = [model_name]
        if "openrouter.ai" in self.base_url and model_name != "openrouter/free":
            models_to_try.append("openrouter/free")

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout_s) as client:
            for candidate_model in models_to_try:
                payload["model"] = candidate_model
                try:
                    resp = client.post(
                        f"{self.base_url}/chat/completions", headers=headers, json=payload
                    )
                    if resp.status_code == 429 and candidate_model != models_to_try[-1]:
                        last_exc = httpx.HTTPStatusError(
                            f"429 rate-limited on {candidate_model}",
                            request=resp.request,
                            response=resp,
                        )
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    if candidate_model == models_to_try[-1]:
                        raise
        if data is None:
            raise last_exc or RuntimeError("LLM request failed with no response payload.")
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cached_tokens = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
        tool_calls = [
            ToolCallRequest(
                id=tc["id"],
                name=tc["function"]["name"],
                arguments=tc["function"].get("arguments", {})
                if isinstance(tc["function"].get("arguments"), dict)
                else json.loads(tc["function"].get("arguments") or "{}"),
            )
            for tc in message.get("tool_calls", [])
        ]
        return LLMResponse(
            content=message.get("content") or "",
            model=data.get("model", payload["model"]),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(request.model, prompt_tokens, completion_tokens, cached_tokens),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
        )


def get_live_llm() -> OpenAICompatibleLLM:
    """Return a real OpenAI-compatible LLM client configured from `.env`."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "LLM_API_KEY is not set. Copy .env.example to .env and configure your OpenRouter/Groq/Gemini key."
        )
    return OpenAICompatibleLLM(
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=api_key,
    )
