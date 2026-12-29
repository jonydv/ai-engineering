from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from llm_lab.attention import softmax


class SamplingStats(BaseModel):
    temperature: float
    top_p: float
    kept_tokens: int
    entropy_bits: float
    top_token_prob: float


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        # Greedy argmax limit.
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs
    return softmax(logits.astype(np.float64) / temperature, axis=-1)


def apply_top_p(probs: np.ndarray, top_p: float) -> np.ndarray:
    """Nucleus sampling: keep the smallest set of highest-probability tokens whose sum >= top_p."""
    if top_p >= 1.0:
        return probs / np.sum(probs)
    order = np.argsort(-probs)
    sorted_probs = probs[order]
    cum = np.cumsum(sorted_probs)
    keep_mask = cum <= top_p
    # Always keep at least the token that crosses the top_p threshold.
    first_cross = int(np.argmax(cum >= top_p))
    keep_mask[: first_cross + 1] = True

    filtered = np.zeros_like(probs)
    filtered[order[keep_mask]] = sorted_probs[keep_mask]
    return filtered / np.sum(filtered)


def distribution_stats(logits: np.ndarray, temperature: float, top_p: float) -> SamplingStats:
    probs = apply_top_p(apply_temperature(logits, temperature), top_p)
    nz = probs[probs > 1e-12]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return SamplingStats(
        temperature=temperature,
        top_p=top_p,
        kept_tokens=int(np.sum(probs > 1e-12)),
        entropy_bits=round(entropy, 4),
        top_token_prob=round(float(np.max(probs)), 4),
    )


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.7,
    top_p: float = 0.9,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0:
        return int(np.argmax(logits))
    probs = apply_top_p(apply_temperature(logits, temperature), top_p)
    generator = rng or np.random.default_rng()
    return int(generator.choice(len(probs), p=probs))
