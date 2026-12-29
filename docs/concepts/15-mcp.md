# 15. Model Context Protocol (MCP)

- **Pillar:** AI Agents & Tools
- **Implementation in this repo:** [`mcp_server.py`](../../03-mcp-multiagent-ops/src/mcp_ops/mcp_server.py)

## 1. How does it work?
Open JSON-RPC protocol standardizing how host apps/clients discover (`tools/list`) and invoke (`tools/call`) tools, resources, and prompts across decoupled servers (files, DBs, APIs).

## 2. Why is it needed?
Eliminates `M x N` bespoke glue integrations between every AI client and every enterprise tool/data source.

## 3. When should you use it?
When multiple internal agents or IDE/chat clients need standardized, governed access to shared enterprise tools.

## 4. What are its limitations and trade-offs?
Expands the attack surface if servers lack least-privilege scoping, auth, and audit logging. Too many exposed tools also bloat prompt tokens and confuse tool selection.
