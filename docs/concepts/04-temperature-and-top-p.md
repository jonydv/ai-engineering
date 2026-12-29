# 4. Temperature & Top-p

- **Pillar:** LLM Fundamentals
- **Implementation in this repo:** [`sampling.py`](../../02-llm-core-and-inference-lab/src/llm_lab/sampling.py)

## 1. How does it work?
Temperature rescales logits before softmax (lower sharpens the peak; higher flattens it). Top-p (nucleus sampling) keeps only the smallest set of top tokens whose cumulative probability reaches `p`.

## 2. Why is it needed?
Controls the trade-off between deterministic, repeatable outputs and creative diversity during next-token decoding.

## 3. When should you use it?
Use `temperature=0.0` (or low `0.1-0.2`) for JSON extraction, SQL, classification, and tool calling. Use higher temperature (`0.7-1.0`) with `top_p=0.9` for brainstorming or drafting.

## 4. What are its limitations and trade-offs?
High temperature increases hallucination and schema-breakage risk; `temperature=0` reduces randomness but cannot eliminate floating-point/batching non-determinism across distributed GPUs.
