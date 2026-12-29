# AI Engineering Portfolio

Building blocks for an incident copilot: retrieval over runbooks, tool-using agents and an LLM gateway.

## Status

This is work in progress. The structure, interfaces and tests are real, but several AI components are still simulated so that everything runs offline and without API keys.

| Area | Today | Planned |
| --- | --- | --- |
| LLM | Deterministic mock in tests and scripts; OpenAI-compatible client in the two APIs | Real model evaluations |
| Embeddings | Feature hashing with a hand-written synonym list | Embedding model |
| Reranker | Lexical overlap heuristic | Cross-encoder |
| Vector index | In-memory NumPy implementations | PostgreSQL with pgvector |
| RAG metrics | Lexical overlap scores | LLM judge validated against human labels |
| Agents | Scripted responses | Native tool calling |
| MCP | In-process JSON-RPC imitation, not the protocol | Official MCP SDK |
| Guardrails | Regex baseline, easy to bypass | Layered permissions, approval and a classifier |
| Costs | Illustrative prices | Provider usage data |

## Layout

| Path | Content |
| --- | --- |
| [`01-enterprise-knowledge-rag`](./01-enterprise-knowledge-rag) | Chunking, hybrid search, reranking, citations, abstention |
| [`03-mcp-multiagent-ops`](./03-mcp-multiagent-ops) | Tools and agent loop for incident investigation |
| [`04-ai-gateway-guardrails-llmops`](./04-ai-gateway-guardrails-llmops) | Gateway with guardrails, response cache, routing and traces |
| [`labs/llm-internals`](./labs/llm-internals) | Attention, sampling, KV cache and quantization in NumPy |
| `packages/shared` | LLM client, settings, token budgeting, traces |
| `evals/` | Red-team data |

The gateway does not yet sit in front of the retrieval and agent services.

## Quickstart

No API key is needed for tests and scripts.

```bash
uv sync --extra dev
uv run pytest
uv run python 01-enterprise-knowledge-rag/scripts/run_eval.py
uv run python 03-mcp-multiagent-ops/scripts/run_incident_demo.py
uv run python 04-ai-gateway-guardrails-llmops/scripts/run_redteam.py
```

## Running the APIs

The APIs call a real model. Copy `.env.example` to `.env`, choose one provider block and set its key.

| Provider | Where to get a key |
| --- | --- |
| Groq | https://console.groq.com/keys |
| Google AI Studio | https://aistudio.google.com/apikey |
| OpenRouter | https://openrouter.ai/keys |

```bash
uv run uvicorn enterprise_rag.api:app
uv run uvicorn ai_gateway.api:app --port 8001
```

With Docker: `docker compose up --build`.

The APIs have no authentication or rate limiting yet. Do not expose them publicly with a paid key.

## Quality checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python scripts/check_no_comments.py
uv run pre-commit install
```

## License

MIT, see [LICENSE](./LICENSE).
