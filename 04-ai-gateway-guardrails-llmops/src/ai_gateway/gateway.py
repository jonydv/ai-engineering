from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai_shared import (
    DeterministicMockLLM,
    LLMProvider,
    LLMRequest,
    Message,
    TokenCounter,
    TraceRecorder,
)
from pydantic import BaseModel, Field

from ai_gateway.guardrails import PromptInjectionGuard
from ai_gateway.optimizer import AsyncBatchQueue, ContextTrimmer, ModelRouter, SemanticCache


class GatewayResponse(BaseModel):
    answer: str
    model_used: str
    route_tier: str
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


class AIGateway:
    """Production AI Gateway wrapping Guardrails, C-R-T-B optimizations, and structured tracing."""

    def __init__(
        self,
        llm: LLMProvider | None = None,
        *,
        tracer: TraceRecorder | None = None,
        cache: SemanticCache | None = None,
        router: ModelRouter | None = None,
        trimmer: ContextTrimmer | None = None,
        guard: PromptInjectionGuard | None = None,
        batch_queue: AsyncBatchQueue | None = None,
    ) -> None:
        self.llm = llm or DeterministicMockLLM()
        self.tracer = tracer or TraceRecorder()
        self.cache = cache or SemanticCache()
        self.router = router or ModelRouter()
        self.trimmer = trimmer or ContextTrimmer()
        self.guard = guard or PromptInjectionGuard()
        self.batch_queue = batch_queue or AsyncBatchQueue()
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
        user_query = next((m.content for m in reversed(messages) if m.role == "user"), "")

        with trace.span("gateway_request", kind="server"):
            # 1. Input guardrail check (direct prompt injection).
            with trace.span("guardrail_input", kind="security"):
                in_check = self.guard.inspect_text(user_query, source="direct")
                if not in_check.allowed:
                    self.total_blocked += 1
                    summary = trace.summary()
                    return GatewayResponse(
                        answer="Request blocked by security policy: suspected prompt injection.",
                        model_used="none",
                        route_tier="blocked",
                        blocked=True,
                        block_reason=", ".join(f.rule_id for f in in_check.findings),
                        latency_ms=summary["total_duration_ms"],
                        trace_id=trace.trace_id,
                        findings=[f.rule_id for f in in_check.findings],
                    )

            # 2. Optional untrusted context sanitization (indirect prompt injection).
            all_findings = [f.rule_id for f in in_check.findings]
            working_messages = list(messages)
            if untrusted_context:
                with trace.span("guardrail_context", kind="security"):
                    ctx_check = self.guard.sanitize_untrusted_context(untrusted_context)
                    all_findings.extend(f.rule_id for f in ctx_check.findings)
                    working_messages.insert(
                        max(0, len(working_messages) - 1),
                        Message(role="user", content=f"Reference data:\n{ctx_check.sanitized_text}"),
                    )

            # 3. Context trimming (T).
            tokens_saved = 0
            if use_trimming:
                with trace.span("context_trim", kind="optimizer"):
                    working_messages, tokens_saved = self.trimmer.trim(working_messages)

            # 4. Semantic cache lookup (C).
            cache_key_text = user_query if not untrusted_context else f"{user_query}\n{untrusted_context}"
            if use_cache:
                with trace.span("cache_lookup", kind="cache") as sp:
                    cached = self.cache.get(cache_key_text)
                    sp.attributes["hit"] = cached is not None
                    if cached is not None:
                        summary = trace.summary()
                        return GatewayResponse(
                            answer=cached.response,
                            model_used=cached.model,
                            route_tier="cache",
                            cache_hit=True,
                            tokens_saved_by_trim=tokens_saved,
                            prompt_tokens=0,
                            completion_tokens=0,
                            cost_usd=0.0,
                            latency_ms=summary["total_duration_ms"],
                            trace_id=trace.trace_id,
                            findings=all_findings,
                        )

            # 5. Model routing (R).
            prompt_tokens_est = self._counter.count_messages(working_messages)
            if use_routing:
                decision = self.router.route(user_query, prompt_tokens=prompt_tokens_est)
            else:
                decision = self.router.route(user_query, prompt_tokens=10_000)  # force frontier

            # 6. LLM call.
            req = LLMRequest(messages=working_messages, model=decision.model, temperature=0.0)
            with trace.span("llm_call", kind="llm", model=decision.model) as sp:
                resp = self.llm.generate(req)
                sp.prompt_tokens = resp.prompt_tokens
                sp.completion_tokens = resp.completion_tokens
                sp.cost_usd = resp.cost_usd

            # 7. Output leak check.
            with trace.span("guardrail_output", kind="security"):
                out_check = self.guard.inspect_output(resp.content)
                all_findings.extend(f.rule_id for f in out_check.findings)
                final_answer = out_check.sanitized_text

            if use_cache and out_check.allowed:
                self.cache.put(
                    cache_key_text,
                    final_answer,
                    resp.model,
                    resp.prompt_tokens,
                    resp.completion_tokens,
                )

            self.total_cost_usd += resp.cost_usd
            summary = trace.summary()
            return GatewayResponse(
                answer=final_answer,
                model_used=resp.model,
                route_tier=decision.tier,
                tokens_saved_by_trim=tokens_saved,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=summary["total_duration_ms"],
                trace_id=trace.trace_id,
                findings=all_findings,
            )

    def metrics(self) -> dict[str, Any]:
        total_lookups = self.cache.hits + self.cache.misses
        return {
            "total_requests": self.total_requests,
            "total_blocked": self.total_blocked,
            "cache_hit_rate": round(self.cache.hits / max(1, total_lookups), 4),
            "total_cost_usd": round(self.total_cost_usd, 8),
            "pending_batch_jobs": self.batch_queue.pending_count,
            "recorded_spans": len(self.tracer.spans),
        }
