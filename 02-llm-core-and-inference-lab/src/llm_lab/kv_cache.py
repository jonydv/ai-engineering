from __future__ import annotations

import time

import numpy as np
from pydantic import BaseModel

from llm_lab.attention import causal_mask, scaled_dot_product_attention


class KVCacheBenchmarkResult(BaseModel):
    prompt_len: int
    decode_steps: int
    no_cache_ms: float
    with_cache_ms: float
    speedup: float
    prefill_ms: float
    decode_tokens_per_sec_cached: float
    max_abs_diff: float


def benchmark_kv_cache(
    prompt_len: int = 128,
    decode_steps: int = 48,
    d_model: int = 128,
    seed: int = 42,
) -> KVCacheBenchmarkResult:
    """Compare autoregressive self-attention decode WITHOUT vs WITH KV Cache.

    Without cache: every new token recomputes K and V for the entire sequence (O(T^2)).
    With cache: prefill runs once on the prompt; each decode step projects only the new token (O(T)).
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(d_model)
    w_q = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)
    w_k = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)
    w_v = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)

    prompt = rng.normal(0, 1, size=(prompt_len, d_model)).astype(np.float32)
    new_tokens = rng.normal(0, 1, size=(decode_steps, d_model)).astype(np.float32)

    # 1. Baseline: no KV cache (recompute Q, K, V for full history at every step).
    seq_no_cache = prompt.copy()
    last_no_cache: np.ndarray | None = None
    t0 = time.perf_counter()
    for step in range(decode_steps):
        seq_no_cache = np.vstack([seq_no_cache, new_tokens[step : step + 1]])
        q = seq_no_cache @ w_q
        k = seq_no_cache @ w_k
        v = seq_no_cache @ w_v
        out, _ = scaled_dot_product_attention(q, k, v, mask=causal_mask(len(seq_no_cache)))
        last_no_cache = out[-1]
    no_cache_ms = (time.perf_counter() - t0) * 1000

    # 2. Cached: prefill prompt once, then append 1 K/V row per decode step.
    t1 = time.perf_counter()
    _ = prompt @ w_q
    k_cache = prompt @ w_k
    v_cache = prompt @ w_v
    prefill_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    last_cached: np.ndarray | None = None
    for step in range(decode_steps):
        tok = new_tokens[step : step + 1]
        q_new = tok @ w_q
        k_new = tok @ w_k
        v_new = tok @ w_v
        k_cache = np.vstack([k_cache, k_new])
        v_cache = np.vstack([v_cache, v_new])
        out, _ = scaled_dot_product_attention(q_new, k_cache, v_cache, mask=None)
        last_cached = out[0]
    decode_ms = (time.perf_counter() - t2) * 1000
    with_cache_ms = prefill_ms + decode_ms

    assert last_no_cache is not None and last_cached is not None
    max_diff = float(np.max(np.abs(last_no_cache - last_cached)))
    tps = decode_steps / max(decode_ms / 1000.0, 1e-9)

    return KVCacheBenchmarkResult(
        prompt_len=prompt_len,
        decode_steps=decode_steps,
        no_cache_ms=round(no_cache_ms, 2),
        with_cache_ms=round(with_cache_ms, 2),
        speedup=round(no_cache_ms / max(with_cache_ms, 1e-6), 2),
        prefill_ms=round(prefill_ms, 2),
        decode_tokens_per_sec_cached=round(tps, 1),
        max_abs_diff=round(max_diff, 6),
    )
