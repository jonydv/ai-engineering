# Incident Operations Agents

A ReAct loop with validated tool calls over sandboxed logs, a read-only SQLite metrics table and a fake service status API.

| Module | Content |
| --- | --- |
| `tools.py` | Pydantic argument schemas, error envelopes, approval flag, retries on transient errors |
| `mcp_server.py` | In-process server that imitates the MCP request shapes; it does not speak the protocol |
| `react_agent.py` | Reason, act, observe loop with step limit and repeated-call detection |
| `multi_agent.py` | Three scripted workers and a rule-based reviewer |

The model responses in the demo are scripted: it shows the control flow, not model reasoning.

```bash
uv run python 03-mcp-multiagent-ops/scripts/run_incident_demo.py
```
