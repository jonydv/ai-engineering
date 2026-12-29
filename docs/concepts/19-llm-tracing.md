# 19. LLM Tracing

- **Pillar:** Evaluation, Safety & Ops
- **Implementation in this repo:** [`telemetry.py`](../../packages/shared/src/ai_shared/telemetry.py)

## 1. How does it work?
Records structured hierarchical spans for every step in a request (`Request -> Guardrail -> Retrieve -> LLM -> Tool -> Output`), capturing latency, prompt/completion tokens, model, errors, and cost.

## 2. Why is it needed?
When an answer is slow, expensive, or wrong, standard HTTP logs only show a single 200 OK. Traces expose which exact step failed or bottlenecked.

## 3. When should you use it?
Mandatory before going to production for any RAG pipeline, AI gateway, or multi-step agent.

## 4. What are its limitations and trade-offs?
Logging raw prompts/responses risks storing PII or secrets and incurs storage overhead—apply redaction, sampling, and retention policies.
