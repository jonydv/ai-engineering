from __future__ import annotations

from pydantic import BaseModel


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing for cost estimation and FinOps comparisons."""

    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Illustrative benchmark prices (USD / 1M tokens) for relative routing & FinOps demos.
    "small-fast": ModelPricing(input_per_1m=0.15, cached_input_per_1m=0.075, output_per_1m=0.60),
    "frontier-reasoning": ModelPricing(input_per_1m=2.50, cached_input_per_1m=1.25, output_per_1m=10.00),
    "local-ollama": ModelPricing(input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, cached_input_per_1m=0.075, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, cached_input_per_1m=1.25, output_per_1m=10.00),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int = 0,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    table = pricing_table or DEFAULT_PRICING
    pricing = table.get(model, DEFAULT_PRICING["small-fast"])
    uncached = max(0, prompt_tokens - cached_prompt_tokens)
    cost = (
        (uncached / 1_000_000) * pricing.input_per_1m
        + (cached_prompt_tokens / 1_000_000) * pricing.cached_input_per_1m
        + (completion_tokens / 1_000_000) * pricing.output_per_1m
    )
    return round(cost, 8)
