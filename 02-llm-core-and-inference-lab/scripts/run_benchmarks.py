"""Run all CPU-friendly benchmarks for Project 02: Sampling, KV Cache, Quantization, LoRA/QLoRA."""

from __future__ import annotations

import numpy as np
from llm_lab.adaptation_matrix import adaptation_decision_matrix
from llm_lab.attention import MultiHeadSelfAttention
from llm_lab.kv_cache import benchmark_kv_cache
from llm_lab.lora import compare_adaptation_methods
from llm_lab.quantization import benchmark_quantization
from llm_lab.sampling import distribution_stats


def main() -> None:
    print("\n1. Multi-Head Causal Self-Attention Sanity Check")
    tokens = ["The", "cat", "slept", "because", "it"]
    x = np.random.default_rng(0).normal(size=(len(tokens), 32)).astype(np.float32)
    _, weights = MultiHeadSelfAttention(d_model=32, num_heads=4).forward(x, causal=True)
    it_weights = weights[0, -1]
    print("   Head 0 weights for token 'it':", {t: round(float(w), 3) for t, w in zip(tokens, it_weights, strict=False)})

    print("\n2. Temperature & Top-p Sampling Sweep")
    logits = np.array([4.0, 2.8, 1.9, 1.2, 0.5, 0.1, -0.3, -1.0], dtype=np.float32)
    print(f"   {'Temp':>5} {'Top-p':>6} {'Kept':>5} {'Entropy':>9} {'P(top1)':>9}")
    for temp, top_p in ((0.0, 1.0), (0.5, 0.9), (1.0, 0.9), (1.5, 0.9)):
        st = distribution_stats(logits, temp, top_p)
        print(f"   {st.temperature:>5.1f} {st.top_p:>6.1f} {st.kept_tokens:>5} {st.entropy_bits:>9.4f} {st.top_token_prob:>9.4f}")

    print("\n3. KV Cache Benchmark (Prefill + Decode)")
    kv = benchmark_kv_cache(prompt_len=192, decode_steps=64, d_model=128)
    print(
        f"   no_cache={kv.no_cache_ms:.2f}ms | with_cache={kv.with_cache_ms:.2f}ms | "
        f"speedup={kv.speedup:.2f}x | prefill={kv.prefill_ms:.2f}ms | "
        f"cached_decode={kv.decode_tokens_per_sec_cached:.0f} tok/s | max_diff={kv.max_abs_diff}"
    )

    print("\n4. Quantization Trade-off Table (7B parameter reference)")
    print(f"   {'Dtype':<6} {'Bits':>5} {'7B RAM (MB)':>12} {'Comp.':>7} {'RMSE':>10} {'CosSim':>10}")
    for r in benchmark_quantization():
        print(
            f"   {r.dtype:<6} {r.bits_per_weight:>5} {r.memory_mb_for_7b_params:>12.1f} "
            f"{r.compression_ratio:>6.2f}x {r.rmse:>10.6f} {r.cosine_similarity:>10.6f}"
        )

    print("\n5. LoRA vs QLoRA Parameter & Memory Savings (d_model=4096, r=16)")
    print(f"   {'Method':<28} {'Trainable %':>12} {'7B Base GB':>11}")
    for m in compare_adaptation_methods(d_model=4096, rank=16):
        print(f"   {m.method:<28} {m.trainable_pct:>11.3f}% {m.base_weight_memory_gb_7b:>10.1f}")

    print("\n6. Prompting vs RAG vs Fine-Tuning Matrix")
    for opt in adaptation_decision_matrix():
        print(f"   - {opt.approach}: {opt.best_when}")


if __name__ == "__main__":
    main()
