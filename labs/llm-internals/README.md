# LLM Internals Lab

Small NumPy implementations for studying how inference works. They run on CPU in seconds.

| Module | Content |
| --- | --- |
| `attention.py` | Scaled dot-product and multi-head causal attention |
| `sampling.py` | Temperature and nucleus sampling |
| `kv_cache.py` | Decode speed with and without a key-value cache |
| `quantization.py` | FP16, INT8 and INT4 reconstruction error |

```bash
uv run python labs/llm-internals/scripts/run_benchmarks.py
```
