# 9. Prompting vs. RAG vs. Fine-tuning

- **Pillar:** Tuning & Inference
- **Implementation in this repo:** [`adaptation_matrix.py`](../../02-llm-core-and-inference-lab/src/llm_lab/adaptation_matrix.py)

## 1. How does it work?
Decision framework matching the fix to the failure mode: Prompting sets instructions, RAG supplies external/fresh facts, Fine-tuning teaches consistent behavior/format/style, and Both combines them.

## 2. Why is it needed?
Prevents teams from spending weeks fine-tuning a model when they actually needed retrieval—or stuffing huge style guides into every prompt when fine-tuning would cut cost.

## 3. When should you use it?
Start with prompting. Add RAG for private/changing knowledge. Fine-tune for strict formats, tone, domain classification, or distilling a frontier model into a small fast one.

## 4. What are its limitations and trade-offs?
Fine-tuning is not a reliable knowledge store and risks staleness/forgetting; RAG adds prompt tokens and latency. Combining both has the highest maintenance overhead.
