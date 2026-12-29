# 1. Tokens & Context Windows

- **Pillar:** LLM Fundamentals
- **Implementation in this repo:** [`tokens.py`](../../packages/shared/src/ai_shared/tokens.py)

## 1. How does it work?
Models process subword tokens (via BPE/cl100k_base), not words or characters. The context window is the fixed ceiling shared by system prompt, chat history, retrieved documents, user question, and reserved output tokens.

## 2. Why is it needed?
Without explicit token accounting, growing chat histories or retrieved chunks silently overflow the window, truncate critical instructions, or spike API costs and latency.

## 3. When should you use it?
Every production LLM app needs a token counter and budget manager—especially RAG pipelines, multi-turn assistants, and agents accumulating tool observations.

## 4. What are its limitations and trade-offs?
Larger context windows increase KV-cache memory, latency (prefill), and cost, and can still suffer from 'lost in the middle' recall degradation. Always pack deliberately rather than dumping everything in.
