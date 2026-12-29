# 3. Self-Attention

- **Pillar:** LLM Fundamentals
- **Implementation in this repo:** [`attention.py`](../../02-llm-core-and-inference-lab/src/llm_lab/attention.py)

## 1. How does it work?
Each token projects into Query (Q), Key (K), and Value (V) vectors and weights all visible tokens via `softmax((Q K^T) / sqrt(d_k)) V`. Causal masking blocks future positions during autoregressive generation.

## 2. Why is it needed?
Allows the model to resolve long-range dependencies in parallel (e.g., linking 'it' back to 'cat') without the sequential bottleneck of RNNs.

## 3. When should you use it?
Core building block of Transformers—use causal attention for decoder-only generation and bidirectional attention for encoders/rerankers.

## 4. What are its limitations and trade-offs?
Standard attention scales `O(n^2)` in sequence length for both compute and memory, driving the need for FlashAttention, KV caching, and chunking.
