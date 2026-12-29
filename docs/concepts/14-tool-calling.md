# 14. Tool Calling

- **Pillar:** AI Agents & Tools
- **Implementation in this repo:** [`tools.py`](../../03-mcp-multiagent-ops/src/mcp_ops/tools.py)

## 1. How does it work?
The model receives JSON Schemas describing available tools and emits a structured function-call request; your application validates arguments (e.g., Pydantic), executes safely, and returns the result as an observation.

## 2. Why is it needed?
LLMs cannot safely execute code or hit APIs directly. Tool calling creates a typed, auditable boundary between probabilistic reasoning and deterministic execution.

## 3. When should you use it?
Whenever an AI system needs live data, calculations, database queries, or actions in external systems.

## 4. What are its limitations and trade-offs?
Models can hallucinate parameters or invoke unsafe tools. Validate schemas strictly, add retries/timeouts, separate read-only vs write tools, and require human approval for destructive actions.
