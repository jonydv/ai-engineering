# 16. Multi-Agent Systems

- **Pillar:** AI Agents & Tools
- **Implementation in this repo:** [`multi_agent.py`](../../03-mcp-multiagent-ops/src/mcp_ops/multi_agent.py)

## 1. How does it work?
An Orchestrator delegates subtasks to specialist agents with isolated prompts and tool permissions (e.g., Researcher, Data Analyst, Status Agent), then merges and verifies outputs via a Reviewer.

## 2. Why is it needed?
Prevents one giant prompt from drowning in dozens of tools and conflicting instructions, improving modularity and least-privilege security.

## 3. When should you use it?
Only when tasks genuinely decompose into distinct roles/domains that benefit from separate tool scopes, models, or independent verification.

## 4. What are its limitations and trade-offs?
Adds latency, token overhead, debugging difficulty, and failure compounding. Always benchmark against a well-prompted single agent before scaling out.
