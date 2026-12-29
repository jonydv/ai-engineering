# 20. Cost & Latency Optimization

- **Pillar:** Evaluation, Safety & Ops
- **Implementation in this repo:** [`optimizer.py`](../../04-ai-gateway-guardrails-llmops/src/ai_gateway/optimizer.py)

## 1. How does it work?
Applies four practical levers (**C-R-T-B**): **C**ache (semantic + prompt prefix caching), **R**oute (small/fast model for easy tasks, frontier for hard ones), **T**rim (compact history & send fewer tokens), and **B**atch (queue non-urgent jobs).

## 2. Why is it needed?
Unoptimized frontier-model calls quickly blow up enterprise budgets and exceed interactive p95 latency SLOs.

## 3. When should you use it?
Apply once baseline quality is measured with evals—measure savings against quality regression thresholds.

## 4. What are its limitations and trade-offs?
Aggressive routing can lower accuracy on edge cases; semantic caching risks stale/wrong hits if similarity threshold is too low; batching trades latency for ~50% cost discount.
