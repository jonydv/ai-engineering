from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from typing import Any, Protocol, TypeVar, cast

import httpx2
from openai import OpenAI, RateLimitError
from openai.types.chat import ChatCompletion, ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel, Field, ValidationError

from oncall.core.constants import (
    OPENROUTER_FREE_MODEL,
    OPENROUTER_HOST,
    OPENROUTER_TITLE,
    ModelAlias,
    Role,
)
from oncall.core.schemas import Message, ToolCallRequest
from oncall.core.settings import Settings
from oncall.core.tokens import TokenCounter
from oncall.llm.pricing import estimate_cost_usd

DEFAULT_MAX_TOKENS = 4096
DEFAULT_FINISH_REASON = "stop"
DEFAULT_MAX_RETRIES = 2
STRUCTURED_ATTEMPTS = 2
MOCK_ECHO_CHARS = 160
TITLE_HEADER = "X-Title"
JSON_SCHEMA_FORMAT = "json_schema"
MISSING_API_KEY_MESSAGE = (
    "LLM_API_KEY is not set. Copy .env.example to .env and configure your provider key."
)
SCHEMA_INSTRUCTION = "Reply with a single JSON object that matches this JSON schema:\n{schema}"
REPAIR_INSTRUCTION = "That reply was not valid: {error}\nReply again with only the JSON object."

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class LLMRequest(BaseModel):
    messages: list[Message]
    model: str = ModelAlias.SMALL
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    tools: list[ToolDefinition] = Field(default_factory=list)
    response_schema: dict[str, Any] | None = None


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


def _extract_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def generate_structured(
    llm: LLMProvider, request: LLMRequest, schema: type[SchemaT]
) -> tuple[SchemaT, LLMResponse]:
    json_schema = schema.model_json_schema()
    instruction = SCHEMA_INSTRUCTION.format(schema=json.dumps(json_schema))
    *history, last = request.messages
    messages = [*history, Message(role=last.role, content=f"{last.content}\n\n{instruction}")]
    error = ""
    for _ in range(STRUCTURED_ATTEMPTS):
        response = llm.generate(
            request.model_copy(update={"messages": messages, "response_schema": json_schema})
        )
        try:
            return schema.model_validate_json(_extract_json(response.content)), response
        except ValidationError as failure:
            error = str(failure)
            messages = [
                *messages,
                Message(role=Role.ASSISTANT, content=response.content),
                Message(role=Role.USER, content=REPAIR_INSTRUCTION.format(error=error)),
            ]
    raise StructuredOutputError(error)


def _to_wire(message: Message) -> dict[str, Any]:
    wire = message.model_dump(exclude_none=True, exclude={"tool_calls"})
    if message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    return wire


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


class OpenAICompatibleLLM:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        allow_fallback: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.settings = settings or Settings()
        uses_openrouter = OPENROUTER_HOST in self.settings.llm_base_url
        self._fallback_model = OPENROUTER_FREE_MODEL if uses_openrouter and allow_fallback else None
        self._extra_body = (
            {"reasoning": {"enabled": False}}
            if uses_openrouter and not self.settings.llm_reasoning
            else None
        )
        self._client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key.get_secret_value(),
            timeout=self.settings.llm_timeout_s,
            max_retries=max_retries,
            default_headers={TITLE_HEADER: OPENROUTER_TITLE} if uses_openrouter else None,
            http_client=http_client,
        )

    def resolve_model(self, model: str) -> str:
        if model == ModelAlias.SMALL:
            return self.settings.llm_small_model
        if model == ModelAlias.LARGE:
            return self.settings.llm_large_model or self.settings.llm_small_model
        return model

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "extra_body": self._extra_body,
            "messages": [_to_wire(m) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": tool.model_dump()} for tool in request.tools
            ]
        if request.response_schema is not None:
            payload["response_format"] = {
                "type": JSON_SCHEMA_FORMAT,
                JSON_SCHEMA_FORMAT: {"name": "response", "schema": request.response_schema},
            }
        return payload

    def _complete(self, model: str, payload: dict[str, Any]) -> ChatCompletion:
        create = cast(Callable[..., ChatCompletion], self._client.chat.completions.create)
        try:
            return create(model=model, **payload)
        except RateLimitError:
            if self._fallback_model is None or model == self._fallback_model:
                raise
            return create(model=self._fallback_model, **payload)

    def generate(self, request: LLMRequest) -> LLMResponse:
        model = self.resolve_model(request.model)
        started_at = time.perf_counter()
        completion = self._complete(model, self._payload(request))
        latency_ms = _elapsed_ms(started_at)
        choice = completion.choices[0]
        usage = completion.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        details = usage.prompt_tokens_details if usage else None
        cached_tokens = (details.cached_tokens or 0) if details else 0
        billed = (usage.model_extra or {}).get("cost") if usage else None
        return LLMResponse(
            content=choice.message.content or "",
            model=completion.model or model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_tokens,
            latency_ms=latency_ms,
            cost_usd=float(billed)
            if billed is not None
            else estimate_cost_usd(request.model, prompt_tokens, completion_tokens, cached_tokens),
            tool_calls=[
                ToolCallRequest(
                    id=call.id,
                    name=call.function.name,
                    arguments=json.loads(call.function.arguments or "{}"),
                )
                for call in choice.message.tool_calls or []
                if isinstance(call, ChatCompletionMessageFunctionToolCall)
            ],
            finish_reason=choice.finish_reason or DEFAULT_FINISH_REASON,
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        create = cast(Callable[..., Any], self._client.chat.completions.create)
        chunks = create(
            model=self.resolve_model(request.model), stream=True, **self._payload(request)
        )
        for chunk in chunks:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


def get_live_llm(settings: Settings | None = None) -> OpenAICompatibleLLM:
    resolved = settings or Settings()
    if not resolved.llm_api_key.get_secret_value().strip():
        raise RuntimeError(MISSING_API_KEY_MESSAGE)
    return OpenAICompatibleLLM(resolved)
