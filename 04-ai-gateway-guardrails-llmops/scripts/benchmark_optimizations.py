"""Benchmark C-R-T-B cost & latency optimizations vs unoptimized frontier-only baseline."""

from __future__ import annotations

from ai_gateway.gateway import AIGateway
from ai_shared import DeterministicMockLLM, LLMRequest, Message


def _latency_sim_handler(req: LLMRequest) -> str:
    return f"Answer ({req.model}): concise response for production query."


def main() -> None:
    history = [
        Message(role="user", content="Old turn context " * 25),
        Message(role="assistant", content="Old assistant reply " * 25),
        Message(role="user", content="Another old turn " * 20),
        Message(role="assistant", content="Another old reply " * 20),
    ]
    traffic = [
        "What is our RPO target?",
        "What is our RPO target?",  # cache hit
        "How do I check Redis hit rate?",
        "How do I check Redis hit rate?",  # cache hit
        "What is the SOC2 key rotation interval?",
        "What is the SOC2 key rotation interval?",  # cache hit
        "Compare HNSW vs IVF trade-offs and design a multi-step migration architecture?",  # frontier
        "Debug the incident root cause across auth SQL logs and suggest a security audit?",  # frontier
    ]

    baseline_gw = AIGateway(llm=DeterministicMockLLM(handler=_latency_sim_handler, simulated_latency_ms=4.0))
    opt_gw = AIGateway(llm=DeterministicMockLLM(handler=_latency_sim_handler, simulated_latency_ms=4.0))

    base_cost = 0.0
    base_tokens = 0
    for q in traffic:
        r = baseline_gw.handle(
            [*history, Message(role="user", content=q)],
            use_cache=False,
            use_routing=False,
            use_trimming=False,
        )
        base_cost += r.cost_usd
        base_tokens += r.prompt_tokens + r.completion_tokens

    opt_cost = 0.0
    opt_tokens = 0
    cache_hits = 0
    for q in traffic:
        r = opt_gw.handle(
            [*history, Message(role="user", content=q)],
            use_cache=True,
            use_routing=True,
            use_trimming=True,
        )
        opt_cost += r.cost_usd
        opt_tokens += r.prompt_tokens + r.completion_tokens
        cache_hits += int(r.cache_hit)

    savings_pct = ((base_cost - opt_cost) / max(base_cost, 1e-12)) * 100
    tok_saved_pct = ((base_tokens - opt_tokens) / max(base_tokens, 1)) * 100

    print("\nCost & Latency Optimization Benchmark (C-R-T-B)")
    print("-" * 60)
    print(f"Baseline (frontier only) : {base_tokens:>6} tokens | ${base_cost:.6f}")
    print(f"Optimized (C+R+T)        : {opt_tokens:>6} tokens | ${opt_cost:.6f}")
    print(f"Cache hits               : {cache_hits}/{len(traffic)}")
    print(f"Total tokens saved       : {tok_saved_pct:.1f}%")
    print(f"Estimated cost reduction : {savings_pct:.1f}%")


if __name__ == "__main__":
    main()
