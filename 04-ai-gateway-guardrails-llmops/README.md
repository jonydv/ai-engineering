# AI Gateway

A FastAPI service that applies checks and cost controls around an LLM call.

| Module | Content |
| --- | --- |
| `guardrails.py` | Regex injection detection, untrusted-data wrapping, secret redaction |
| `optimizer.py` | Exact-match response cache, keyword router, history trimmer |
| `gateway.py` | Request flow with one trace span per stage |

The regex guardrail is a baseline, not a defense: paraphrases get through. The cost benchmark uses illustrative prices and a mock model.

```bash
uv run python 04-ai-gateway-guardrails-llmops/scripts/run_redteam.py
uv run python 04-ai-gateway-guardrails-llmops/scripts/benchmark_optimizations.py
uv run uvicorn ai_gateway.api:app
```
