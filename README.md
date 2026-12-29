# AI Engineering Enterprise Portfolio

A production-oriented monorepo demonstrating **20 core AI Engineering concepts** across **4 cohesive, medium-sized enterprise projects**. Instead of isolated toy notebooks, every concept is implemented inside realistic system components with automated tests, benchmarks, observability, and interview-ready architecture notes answering:

1. **How does it work?**
2. **Why is it needed?**
3. **When should you use it?**
4. **What are its limitations and trade-offs?**

## System Architecture

```mermaid
flowchart LR
    User["User / Engineer"] --> GW["04: AI Gateway\n(Guardrails, Cache, Router, Tracing)"]
    GW --> RAG["01: Enterprise Knowledge RAG\n(Chunking, Vector Indexes, Hybrid+Rerank, Eval)"]
    GW --> OPS["03: MCP Multi-Agent Ops\n(ReAct, Tool Calling, MCP Server, Orchestrator)"]
    OPS --> RAG
    OPS --> MCP["MCP Server\n(Files / SQLite / API)"]
    LAB["02: LLM Core & Inference Lab\n(Attention, Sampling, LoRA/QLoRA, KV Cache, Quantization)"] -.->|"Model & Serving Decisions"| GW
```

## Projects Overview

| Project | Enterprise Use Case | Primary Concepts |
| --- | --- | --- |
| [`01-enterprise-knowledge-rag`](./01-enterprise-knowledge-rag) | Internal RFC, runbook & security policy assistant with citations and abstention | Tokens & Context, Embeddings, Chunking, Vector Indexes, Hybrid Search & Reranking, RAG, RAG Evaluation |
| [`02-llm-core-and-inference-lab`](./02-llm-core-and-inference-lab) | Support ticket triage model lab (architecture, adaptation & serving trade-offs) | Self-Attention, Temperature & Top-p, Prompt vs RAG vs Fine-Tune, LoRA & QLoRA, KV Cache, Quantization |
| [`03-mcp-multiagent-ops`](./03-mcp-multiagent-ops) | Incident investigation & SRE copilot connected to sandboxed tools | ReAct Agent Loop, Tool Calling, Model Context Protocol (MCP), Multi-Agent Systems |
| [`04-ai-gateway-guardrails-llmops`](./04-ai-gateway-guardrails-llmops) | Production FastAPI gateway protecting and optimizing projects 01 & 03 | Prompt Injection, LLM Tracing, Cost & Latency Optimization |

## 20 / 20 Concept Traceability Matrix

| # | Pillar | Concept | Project | Interview Guide |
| --- | --- | --- | --- | --- |
| 1 | LLM Fundamentals | Tokens & Context Windows | `01-enterprise-knowledge-rag` + `shared` | [Guide](./docs/concepts/01-tokens-and-context.md) |
| 2 | LLM Fundamentals | Embeddings | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/02-embeddings.md) |
| 3 | LLM Fundamentals | Self-Attention | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/03-self-attention.md) |
| 4 | LLM Fundamentals | Temperature & Top-p | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/04-temperature-and-top-p.md) |
| 5 | Retrieval & Knowledge | RAG | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/05-rag.md) |
| 6 | Retrieval & Knowledge | Chunking Strategies | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/06-chunking-strategies.md) |
| 7 | Retrieval & Knowledge | Vector Indexes | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/07-vector-indexes.md) |
| 8 | Retrieval & Knowledge | Hybrid Search & Reranking | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/08-hybrid-search-and-reranking.md) |
| 9 | Tuning & Inference | Prompting vs. RAG vs. Fine-tuning | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/09-prompt-rag-finetune.md) |
| 10 | Tuning & Inference | LoRA & QLoRA | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/10-lora-and-qlora.md) |
| 11 | Tuning & Inference | KV Cache | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/11-kv-cache.md) |
| 12 | Tuning & Inference | Quantization | `02-llm-core-and-inference-lab` | [Guide](./docs/concepts/12-quantization.md) |
| 13 | Agents & Tools | ReAct Agent Loop | `03-mcp-multiagent-ops` | [Guide](./docs/concepts/13-react-agent-loop.md) |
| 14 | Agents & Tools | Tool Calling | `03-mcp-multiagent-ops` | [Guide](./docs/concepts/14-tool-calling.md) |
| 15 | Agents & Tools | Model Context Protocol (MCP) | `03-mcp-multiagent-ops` | [Guide](./docs/concepts/15-mcp.md) |
| 16 | Agents & Tools | Multi-Agent Systems | `03-mcp-multiagent-ops` | [Guide](./docs/concepts/16-multi-agent-systems.md) |
| 17 | Eval, Safety & Ops | RAG Evaluation | `01-enterprise-knowledge-rag` | [Guide](./docs/concepts/17-rag-evaluation.md) |
| 18 | Eval, Safety & Ops | Prompt Injection | `04-ai-gateway-guardrails-llmops` | [Guide](./docs/concepts/18-prompt-injection.md) |
| 19 | Eval, Safety & Ops | LLM Tracing | `04-ai-gateway-guardrails-llmops` | [Guide](./docs/concepts/19-llm-tracing.md) |
| 20 | Eval, Safety & Ops | Cost & Latency Optimization | `04-ai-gateway-guardrails-llmops` | [Guide](./docs/concepts/20-cost-latency-optimization.md) |

## Quickstart (Zero API Keys Required)

Every project includes deterministic local/mock providers so anyone can run tests and benchmarks immediately:

```bash
# Install dependencies (with uv)
uv sync --extra dev

# Run the entire test suite across all 4 projects
uv run pytest

# Lint
uv run ruff check .

# Run key benchmarks
uv run python 01-enterprise-knowledge-rag/scripts/run_eval.py
uv run python 01-enterprise-knowledge-rag/scripts/benchmark_indexes.py
uv run python 02-llm-core-and-inference-lab/scripts/run_benchmarks.py
uv run python 04-ai-gateway-guardrails-llmops/scripts/run_redteam.py
uv run python 04-ai-gateway-guardrails-llmops/scripts/benchmark_optimizations.py
```

## Optional Production Extras

Install optional extras when scaling beyond local CPU demos:

```bash
uv sync --extra rag    # faiss-cpu, tiktoken, sentence-transformers, qdrant-client
uv sync --extra ml     # torch, transformers, peft, accelerate, bitsandbytes (Linux GPU)
uv sync --extra mcp    # official MCP SDK
uv sync --extra otel   # OpenTelemetry OTLP exporter (Arize Phoenix / Langfuse)
```
