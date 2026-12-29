from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class LoRAComparison(BaseModel):
    method: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    base_weight_memory_gb_7b: float


class LoRALinear:
    """Low-Rank Adaptation layer: y = x @ W_frozen + (alpha / r) * (x @ A) @ B.

    Only A and B are updated during training; W_frozen stays untouched (and 4-bit quantized in QLoRA).
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = alpha / rank
        self.w_frozen = rng.normal(0, 0.02, size=(in_features, out_features)).astype(np.float32)
        self.a = rng.normal(0, 1.0 / np.sqrt(in_features), size=(in_features, rank)).astype(np.float32)
        # Standard LoRA initializes B to zeros so delta W = 0 at step 0.
        self.b = np.zeros((rank, out_features), dtype=np.float32)

    @property
    def total_params(self) -> int:
        return self.w_frozen.size + self.a.size + self.b.size

    @property
    def trainable_params(self) -> int:
        return self.a.size + self.b.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.w_frozen) + self.scaling * ((x @ self.a) @ self.b)

    def merge_weights(self) -> np.ndarray:
        """Fold adapter into base weights for zero-overhead inference serving."""
        return self.w_frozen + self.scaling * (self.a @ self.b)


def compare_adaptation_methods(d_model: int = 4096, rank: int = 16) -> list[LoRAComparison]:
    """Compare Full Fine-Tuning vs LoRA (FP16 base) vs QLoRA (4-bit NF4 base)."""
    base_params = d_model * d_model
    adapter_params = 2 * d_model * rank
    return [
        LoRAComparison(
            method="Full Fine-Tune (FP16)",
            total_params=base_params,
            trainable_params=base_params,
            trainable_pct=100.0,
            base_weight_memory_gb_7b=14.0,
        ),
        LoRAComparison(
            method=f"LoRA (r={rank}, FP16 base)",
            total_params=base_params + adapter_params,
            trainable_params=adapter_params,
            trainable_pct=round((adapter_params / base_params) * 100, 3),
            base_weight_memory_gb_7b=14.0,
        ),
        LoRAComparison(
            method=f"QLoRA (r={rank}, 4-bit base)",
            total_params=base_params + adapter_params,
            trainable_params=adapter_params,
            trainable_pct=round((adapter_params / base_params) * 100, 3),
            base_weight_memory_gb_7b=3.5,
        ),
    ]
