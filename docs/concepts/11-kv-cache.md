# 11. KV Cache

- **Pillar:** Tuning & Inference
- **Implementation in this repo:** [`kv_cache.py`](../../02-llm-core-and-inference-lab/src/llm_lab/kv_cache.py)

## 1. How does it work?
Stores previously computed Key and Value tensors per attention layer. The prefill phase processes the whole prompt in parallel; each decode step computes Q/K/V only for the newest token and reuses cached K/V.

## 2. Why is it needed?
Without KV cache, autoregressive decoding recomputes the entire prefix at every step (`O(T^2)`), destroying throughput.

## 3. When should you use it?
Always enabled in production LLM serving engines (vLLM, TGI, SGLang, llama.cpp), often combined with PagedAttention and prefix caching.

## 4. What are its limitations and trade-offs?
Consumes substantial GPU VRAM scaling linearly with batch size, layers, heads, and sequence length—making memory bandwidth the primary bottleneck during decode.
