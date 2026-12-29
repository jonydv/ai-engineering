import json

import httpx2
import pytest
from fakes import scripted_llm
from openai import RateLimitError
from pydantic import BaseModel, SecretStr

from oncall.core.constants import OPENROUTER_FREE_MODEL, Role
from oncall.core.schemas import Message
from oncall.core.settings import Settings
from oncall.llm.client import (
    LLMRequest,
    OpenAICompatibleLLM,
    StructuredOutputError,
    generate_structured,
)

PRIMARY_MODEL = "vendor/primary:free"
REQUEST = LLMRequest(messages=[Message(role=Role.USER, content="hi")])


class Verdict(BaseModel):
    ok: bool


def _completion(model: str) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hello"},
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 0.0},
        },
    )


def _client(allow_fallback: bool, seen: list[str]) -> OpenAICompatibleLLM:
    def handle(request: httpx2.Request) -> httpx2.Response:
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == PRIMARY_MODEL:
            return httpx2.Response(429, json={"error": {"message": "rate limited"}})
        return _completion(model)

    settings = Settings(
        llm_base_url="https://openrouter.ai/api/v1",
        llm_api_key=SecretStr("test"),
        llm_small_model=PRIMARY_MODEL,
    )
    return OpenAICompatibleLLM(
        settings,
        allow_fallback=allow_fallback,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )


def test_rate_limit_falls_back_to_the_free_router():
    seen: list[str] = []

    response = _client(True, seen).generate(REQUEST)

    assert seen == [PRIMARY_MODEL, OPENROUTER_FREE_MODEL]
    assert (response.content, response.prompt_tokens, response.cost_usd) == ("hello", 3, 0.0)


def test_evaluations_never_switch_models_silently():
    with pytest.raises(RateLimitError):
        _client(False, []).generate(REQUEST)


def test_structured_output_is_repaired_once():
    llm = scripted_llm("not json", 'Sure: {"ok": true}')

    verdict, _ = generate_structured(llm, REQUEST, Verdict)

    assert verdict.ok is True


def test_structured_output_gives_up():
    with pytest.raises(StructuredOutputError):
        generate_structured(scripted_llm("no", "still no"), REQUEST, Verdict)
