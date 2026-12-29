import numpy as np
from llm_lab.adaptation_matrix import adaptation_decision_matrix
from llm_lab.attention import MultiHeadSelfAttention
from llm_lab.kv_cache import benchmark_kv_cache
from llm_lab.lora import LoRALinear, compare_adaptation_methods
from llm_lab.quantization import benchmark_quantization
from llm_lab.sampling import distribution_stats, sample_next_token


def test_causal_self_attention_masks_future_tokens():
    x = np.random.default_rng(7).normal(size=(6, 16)).astype(np.float32)
    out, weights = MultiHeadSelfAttention(d_model=16, num_heads=4).forward(x, causal=True)
    assert out.shape == (6, 16)
    # Upper triangle (future tokens) must have zero attention probability.
    assert np.allclose(np.triu(weights[0], k=1), 0.0, atol=1e-5)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)


def test_temperature_and_top_p_sampling():
    logits = np.array([5.0, 2.0, 1.0, 0.0], dtype=np.float32)
    low_t = distribution_stats(logits, temperature=0.3, top_p=0.9)
    high_t = distribution_stats(logits, temperature=1.8, top_p=0.9)
    assert high_t.entropy_bits > low_t.entropy_bits
    assert sample_next_token(logits, temperature=0.0) == 0


def test_kv_cache_matches_un_cached_output():
    res = benchmark_kv_cache(prompt_len=64, decode_steps=20, d_model=32)
    assert res.max_abs_diff < 1e-4
    assert res.with_cache_ms > 0


def test_quantization_and_lora_invariants():
    q_reports = {r.dtype: r for r in benchmark_quantization(num_weights=50_000)}
    assert q_reports["FP16"].rmse < q_reports["INT8"].rmse < q_reports["INT4"].rmse
    assert q_reports["INT4"].compression_ratio == 4.0

    layer = LoRALinear(in_features=64, out_features=64, rank=4)
    x = np.ones((2, 64), dtype=np.float32)
    # Because B starts at 0, initial LoRA output equals frozen base output.
    assert np.allclose(layer.forward(x), x @ layer.w_frozen, atol=1e-6)
    assert layer.trainable_params < layer.total_params * 0.2
    assert len(compare_adaptation_methods()) == 3
    assert len(adaptation_decision_matrix()) == 4
