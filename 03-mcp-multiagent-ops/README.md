# 03 — MCP Multi-Agent Ops

SRE & Incident Response copilot using explicit ReAct loops, validated tool calling, an MCP-compatible server with sandboxed resources, and an Orchestrator–Workers multi-agent topology.

## Concepts Covered

- **ReAct Agent Loop** — `Reason -> Act -> Observe -> Finish` with loop detection and `max_steps` (`src/mcp_ops/react_agent.py`)
- **Tool Calling** — Pydantic v2 schemas, error envelopes, retries, approval gates (`src/mcp_ops/tools.py`)
- **Model Context Protocol (MCP)** — JSON-RPC `initialize`, `tools/list`, `tools/call` across sandboxed files, read-only SQLite, and service status API (`src/mcp_ops/mcp_server.py`)
- **Multi-Agent Systems** — Orchestrator coordinating Researcher, Data Analyst, Status Agent, and Reviewer (`src/mcp_ops/multi_agent.py`)

## Run Locally

```bash
uv run python 03-mcp-multiagent-ops/scripts/run_incident_demo.py
```
