from __future__ import annotations

from pydantic import BaseModel

from oncall.core.constants import ModelAlias

TOKENS_PER_PRICE_UNIT = 1_000_000


class ModelPricing(BaseModel):
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


ILLUSTRATIVE_PRICING: dict[str, ModelPricing] = {
    ModelAlias.SMALL: ModelPricing(
        input_per_1m=0.15, cached_input_per_1m=0.075, output_per_1m=0.60
    ),
    ModelAlias.LARGE: ModelPricing(
        input_per_1m=2.50, cached_input_per_1m=1.25, output_per_1m=10.00
    ),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int = 0,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    table = pricing_table or ILLUSTRATIVE_PRICING
    pricing = table.get(model, ILLUSTRATIVE_PRICING[ModelAlias.SMALL])
    uncached = max(0, prompt_tokens - cached_prompt_tokens)
    cost = (
        uncached * pricing.input_per_1m
        + cached_prompt_tokens * pricing.cached_input_per_1m
        + completion_tokens * pricing.output_per_1m
    ) / TOKENS_PER_PRICE_UNIT
    return round(cost, 8)
