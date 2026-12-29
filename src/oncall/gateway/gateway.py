from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from oncall.core.constants import Role, SpanKind
from oncall.core.schemas import Message
from oncall.core.telemetry import TraceContext, TraceRecorder
from oncall.core.tokens import TokenCounter
from oncall.gateway.constants import BLOCKED_ANSWER, NO_MODEL, REFERENCE_DATA_TEMPLATE, RouteTier
from oncall.gateway.guardrails import PromptInjectionGuard
from oncall.gateway.optimizer import ContextTrimmer, ModelRouter, ResponseCache, RouteDecision
from oncall.llm.client import DeterministicMockLLM, LLMProvider, LLMRequest, LLMResponse


class GatewayResponse(BaseModel):
    answer: str
    model_used: str
    route_tier: RouteTier
    cache_hit: bool = False
    blocked: bool = False
    block_reason: str | None = None
    tokens_saved_by_trim: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    trace_id: str = ""
    findings: list[str] = Field(default_factory=list)


class GatewayMetrics(BaseModel):
    total_requests: int
    total_blocked: int
    cache_hit_rate: float
    total_cost_usd: float
    recorded_spans: int


class AIGateway:
    def __init__(
        self,
        llm: LLMProvider | None = None,
        *,
        tracer: TraceRecorder | None = None,
        cache: ResponseCache | None = None,
        router: ModelRouter | None = None,
        trimmer: ContextTrimmer | None = None,
        guard: PromptInjectionGuard | None = None,
    ) -> None:
        self.llm = llm or DeterministicMockLLM()
        self.tracer = tracer or TraceRecorder()
        self.cache = cache or ResponseCache()
        self.router = router or ModelRouter()
        self.trimmer = trimmer or ContextTrimmer()
        self.guard = guard or PromptInjectionGuard()
        self._counter = TokenCounter()
        self.total_requests = 0
        self.total_blocked = 0
        self.total_cost_usd = 0.0

    def handle(
        self,
        messages: Sequence[Message],
        *,
        untrusted_context: str | None = None,
        use_cache: bool = True,
        use_routing: bool = True,
        use_trimming: bool = True,
    ) -> GatewayResponse:
        self.total_requests += 1
        trace = self.tracer.new_trace()
        user_query = next((m.content for m in reversed(messages) if m.role == Role.USER), "")

        with trace.span("gateway_request", kind=SpanKind.SERVER):
            with trace.span("guardrail_input", kind=SpanKind.SECURITY):
                input_check = self.guard.inspect_text(user_query)
            findings: list[str] = [f.rule_id for f in input_check.findings]
            if not input_check.allowed:
                return self._blocked(trace, findings)

            working = list(messages)
            if untrusted_context:
                working = self._attach_context(trace, working, untrusted_context, findings)
            tokens_saved = 0
            if use_trimming:
                with trace.span("context_trim", kind=SpanKind.OPTIMIZER):
                    working, tokens_saved = self.trimmer.trim(working)

            decision = self._route(user_query, working, use_routing)
            cache_key = ResponseCache.build_key(decision.model, working)
            if use_cache:
                cached = self._lookup(trace, cache_key)
                if cached is not None:
                    return cached.model_copy(
                        update={"tokens_saved_by_trim": tokens_saved, "findings": findings}
                    )

            response = self._call_llm(trace, decision, working)
            with trace.span("guardrail_output", kind=SpanKind.SECURITY):
                output_check = self.guard.inspect_output(response.content)
            findings.extend(f.rule_id for f in output_check.findings)
            if use_cache and output_check.allowed:
                self.cache.put(
                    cache_key,
                    output_check.sanitized_text,
                    response.model,
                    response.prompt_tokens,
                    response.completion_tokens,
                )
            self.total_cost_usd += response.cost_usd
            return GatewayResponse(
                answer=output_check.sanitized_text,
                model_used=response.model,
                route_tier=decision.tier,
                tokens_saved_by_trim=tokens_saved,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost_usd=response.cost_usd,
                latency_ms=trace.summary()["total_duration_ms"],
                trace_id=trace.trace_id,
                findings=findings,
            )

    def _blocked(self, trace: TraceContext, findings: list[str]) -> GatewayResponse:
        self.total_blocked += 1
        return GatewayResponse(
            answer=BLOCKED_ANSWER,
            model_used=NO_MODEL,
            route_tier=RouteTier.BLOCKED,
            blocked=True,
            block_reason=", ".join(findings),
            latency_ms=trace.summary()["total_duration_ms"],
            trace_id=trace.trace_id,
            findings=findings,
        )

    def _attach_context(
        self, trace: TraceContext, messages: list[Message], context: str, findings: list[str]
    ) -> list[Message]:
        with trace.span("guardrail_context", kind=SpanKind.SECURITY):
            check = self.guard.sanitize_untrusted_context(context)
        findings.extend(f.rule_id for f in check.findings)
        reference = Message(
            role=Role.USER, content=REFERENCE_DATA_TEMPLATE.format(data=check.sanitized_text)
        )
        position = max(0, len(messages) - 1)
        return [*messages[:position], reference, *messages[position:]]

    def _route(self, query: str, messages: list[Message], use_routing: bool) -> RouteDecision:
        if not use_routing:
            return self.router.frontier()
        return self.router.route(query, prompt_tokens=self._counter.count_messages(messages))

    def _lookup(self, trace: TraceContext, key: str) -> GatewayResponse | None:
        with trace.span("cache_lookup", kind=SpanKind.CACHE) as span:
            entry = self.cache.get(key)
            span.attributes["hit"] = entry is not None
        if entry is None:
            return None
        return GatewayResponse(
            answer=entry.response,
            model_used=entry.model,
            route_tier=RouteTier.CACHE,
            cache_hit=True,
            latency_ms=trace.summary()["total_duration_ms"],
            trace_id=trace.trace_id,
        )

    def _call_llm(
        self, trace: TraceContext, decision: RouteDecision, messages: list[Message]
    ) -> LLMResponse:
        request = LLMRequest(messages=messages, model=decision.model)
        with trace.span("llm_call", kind=SpanKind.LLM, model=decision.model) as span:
            response = self.llm.generate(request)
            span.prompt_tokens = response.prompt_tokens
            span.completion_tokens = response.completion_tokens
            span.cost_usd = response.cost_usd
        return response

    def metrics(self) -> GatewayMetrics:
        lookups = self.cache.hits + self.cache.misses
        return GatewayMetrics(
            total_requests=self.total_requests,
            total_blocked=self.total_blocked,
            cache_hit_rate=round(self.cache.hits / max(1, lookups), 4),
            total_cost_usd=round(self.total_cost_usd, 8),
            recorded_spans=len(self.tracer.spans),
        )
