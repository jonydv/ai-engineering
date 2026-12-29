from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator

from pydantic import BaseModel

from oncall.core.constants import ENCODING
from oncall.core.tokens import TokenCounter
from oncall.core.tracing import NullTracer, SpanKind, Tracer
from oncall.gateway.cache import ResponseCache
from oncall.gateway.guardrails import redact_secrets
from oncall.gateway.ledger import InMemoryLedger, Usage, UsageLedger
from oncall.llm.client import LLMRequest, LLMResponse, StreamingLLMProvider

LINE_END = "\n"
ERROR_LEVEL = "ERROR"


class BudgetExceededError(RuntimeError):
    pass


class Budget(BaseModel):
    daily_tokens: int = 500_000
    daily_cost_usd: float = 1.0


class GatewayMetrics(BaseModel):
    cache_hits: int
    cache_misses: int
    today: Usage


class Gateway:
    def __init__(
        self,
        llm: StreamingLLMProvider,
        *,
        ledger: UsageLedger | None = None,
        cache: ResponseCache | None = None,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
        resolve_model: Callable[[str], str] = str,
    ) -> None:
        self._llm = llm
        self._ledger = ledger or InMemoryLedger()
        self._cache = cache or ResponseCache()
        self._budget = budget or Budget()
        self._tracer = tracer or NullTracer()
        self._resolve_model = resolve_model
        self._counter = TokenCounter()
        self.cache_hits = 0
        self.cache_misses = 0

    def _check_budget(self) -> None:
        used = self._ledger.today()
        if used.tokens >= self._budget.daily_tokens or used.cost_usd >= self._budget.daily_cost_usd:
            raise BudgetExceededError("The daily model budget is spent.")

    def _key(self, request: LLMRequest) -> str:
        payload = self._resolve_model(request.model) + request.model_dump_json()
        return hashlib.sha256(payload.encode(ENCODING)).hexdigest()

    def generate(self, request: LLMRequest) -> LLMResponse:
        key = self._key(request)
        with self._tracer.span(
            "llm",
            SpanKind.LLM,
            model=self._resolve_model(request.model),
            input=[message.content for message in request.messages],
        ) as span:
            if cached := self._cache.get(key):
                self.cache_hits += 1
                span.update(output=cached.content, metadata={"cache_hit": True})
                return cached.model_copy(update={"cost_usd": 0.0, "latency_ms": 0.0})
            self.cache_misses += 1
            self._check_budget()
            response = self._llm.generate(request)
            response = response.model_copy(update={"content": redact_secrets(response.content)})
            self._ledger.add(response.prompt_tokens + response.completion_tokens, response.cost_usd)
            span.update(
                output=response.content,
                model=response.model,
                usage_details={
                    "input": response.prompt_tokens,
                    "output": response.completion_tokens,
                },
                cost_details={"total": response.cost_usd},
            )
        if response.content or response.tool_calls:
            self._cache.put(key, response)
        return response

    def stream(self, request: LLMRequest, trace_id: str = "") -> Iterator[str]:
        self._check_budget()
        emitted: list[str] = []
        pending = ""
        parent = {"trace_context": {"trace_id": trace_id}} if trace_id else {}
        model = self._resolve_model(request.model)
        try:
            for delta in self._llm.stream(request):
                pending += delta
                complete, separator, rest = pending.rpartition(LINE_END)
                if separator:
                    pending = rest
                    emitted.append(redact_secrets(complete + separator))
                    yield emitted[-1]
        except Exception as error:
            with self._tracer.span("llm_stream", SpanKind.LLM, model=model, **parent) as span:
                span.update(level=ERROR_LEVEL, status_message=type(error).__name__)
            raise
        if pending:
            emitted.append(redact_secrets(pending))
            yield emitted[-1]
        answer = "".join(emitted)
        input_tokens = self._counter.count_messages(request.messages)
        output_tokens = self._counter.count_text(answer)
        self._ledger.add(input_tokens + output_tokens, 0.0)
        with self._tracer.span("llm_stream", SpanKind.LLM, model=model, **parent) as span:
            span.update(
                output=answer,
                usage_details={"input": input_tokens, "output": output_tokens},
            )

    def metrics(self) -> GatewayMetrics:
        return GatewayMetrics(
            cache_hits=self.cache_hits, cache_misses=self.cache_misses, today=self._ledger.today()
        )
