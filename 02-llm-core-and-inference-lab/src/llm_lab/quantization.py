from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class QuantizationReport(BaseModel):
    dtype: str
    bits_per_weight: int
    memory_mb_for_7b_params: float
    compression_ratio: float
    rmse: float
    cosine_similarity: float


def quantize_symmetric(weights: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    """Symmetric linear quantization to signed integer range for `bits` in {4, 8}."""
    qmax = (1 << (bits - 1)) - 1
    max_abs = float(np.max(np.abs(weights)))
    scale = max(max_abs / qmax, 1e-12)
    q = np.clip(np.round(weights / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def dequantize_symmetric(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * scale


def benchmark_quantization(num_weights: int = 200_000, seed: int = 42) -> list[QuantizationReport]:
    """Measure memory footprint and reconstruction fidelity for FP32, FP16, INT8, and INT4."""
    rng = np.random.default_rng(seed)
    w_fp32 = rng.normal(0, 0.02, size=num_weights).astype(np.float32)
    w_norm = float(np.linalg.norm(w_fp32))

    def _metrics(label: str, bits: int, approx: np.ndarray) -> QuantizationReport:
        rmse = float(np.sqrt(np.mean((w_fp32 - approx) ** 2)))
        cos = float(np.dot(w_fp32, approx) / max(w_norm * float(np.linalg.norm(approx)), 1e-12))
        mem_mb_7b = (7_000_000_000 * bits / 8) / (1024 * 1024)
        return QuantizationReport(
            dtype=label,
            bits_per_weight=bits,
            memory_mb_for_7b_params=round(mem_mb_7b, 1),
            compression_ratio=round(16.0 / bits, 2),
            rmse=round(rmse, 6),
            cosine_similarity=round(cos, 6),
        )

    w_fp16 = w_fp32.astype(np.float16).astype(np.float32)
    q8, s8 = quantize_symmetric(w_fp32, bits=8)
    q4, s4 = quantize_symmetric(w_fp32, bits=4)
    return [
        _metrics("FP32", 32, w_fp32),
        _metrics("FP16", 16, w_fp16),
        _metrics("INT8", 8, dequantize_symmetric(q8, s8)),
        _metrics("INT4", 4, dequantize_symmetric(q4, s4)),
    ]
