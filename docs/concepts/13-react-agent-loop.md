# 13. ReAct Agent Loop

- **Pillar:** AI Agents & Tools
- **Implementation in this repo:** [`react_agent.py`](../../03-mcp-multiagent-ops/src/mcp_ops/react_agent.py)

## 1. How does it work?
Interleaves Reasoning traces with Actions and Observations (`Reason -> Act -> Observe -> Stop?`) until the goal is satisfied or a guardrail (`max_steps`, loop detector) halts execution.

## 2. Why is it needed?
Single-shot LLM calls cannot inspect live logs, run queries, or recover from intermediate errors.

## 3. When should you use it?
Use for open-ended multi-step investigations where the exact tool sequence cannot be hardcoded in advance.

## 4. What are its limitations and trade-offs?
Unbounded loops waste tokens, time, and money. Prefer deterministic workflows when the steps are known; always enforce `max_steps`, timeouts, and duplicate-call detection.
