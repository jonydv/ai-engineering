# 3. Enforce human approval in the server, not in the prompt

## Context

The agent reads logs and documents that can contain instructions. In the measured screen, 17% of the injections planted in retrieved context still reach the model.

## Decision

`rollback` requires an HMAC token over the incident, service and version. The model never sees that parameter. The LangGraph agent pauses with `interrupt()` and signs only after a person approves. Queries use a database role that can only read.

## Consequences

- A model that is fully convinced by an injection still cannot change anything by itself.
- External MCP clients need the token to roll back, so they cannot do it by default.
- The person approving is now the last defence against a plausible but wrong action.
