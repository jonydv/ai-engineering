# 18. Prompt Injection

- **Pillar:** Evaluation, Safety & Ops
- **Implementation in this repo:** [`guardrails.py`](../../04-ai-gateway-guardrails-llmops/src/ai_gateway/guardrails.py)

## 1. How does it work?
Untrusted input—directly from the user or indirectly inside retrieved docs/tool outputs—tries to hijack instructions, escape delimiters, exfiltrate secrets, or abuse tools.

## 2. Why is it needed?
LLMs cannot natively separate trusted instructions from untrusted data in the same token stream.

## 3. When should you use it?
Every AI app connected to external documents, web content, emails, or action-taking tools.

## 4. What are its limitations and trade-offs?
No single filter solves prompt injection 100%. Use defense in depth: input scanning, `<untrusted_data>` delimiters, least-privilege tool allow-lists, human-in-the-loop approvals, output secret redaction, and continuous red-teaming.
