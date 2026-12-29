# 04 — AI Gateway, Guardrails & LLMOps

Production FastAPI gateway sitting in front of the RAG and Multi-Agent apps to enforce security, structured tracing, and cost/latency controls.

## Concepts Covered

- **Prompt Injection Defense** — Direct & indirect injection detection, `<untrusted_data>` delimiters, least-privilege tool allow-lists, and output secret redaction (`src/ai_gateway/guardrails.py`)
- **LLM Tracing** — Hierarchical spans with latency, token usage, cost, and waterfall formatter (`ai_shared.telemetry`)
- **Cost & Latency Optimization (C-R-T-B)** — Semantic **C**ache, Complexity **R**outer, Context **T**rimmer, Async **B**atch Queue (`src/ai_gateway/optimizer.py`)

## Run Locally

```bash
# Run prompt injection red-team suite
uv run python 04-ai-gateway-guardrails-llmops/scripts/run_redteam.py

# Run C-R-T-B optimization benchmark
uv run python 04-ai-gateway-guardrails-llmops/scripts/benchmark_optimizations.py

# Start FastAPI Gateway
uv run uvicorn ai_gateway.api:app --app-dir 04-ai-gateway-guardrails-llmops/src --reload
```
