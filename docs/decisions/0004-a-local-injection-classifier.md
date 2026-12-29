# 4. Screen text with regex rules and a local classifier

## Context

Regex rules stopped every attack in the set they were written against and none of the 60 attacks of a third-party set.

| Attacks that pass | Regex | Regex and classifier |
| --- | --- | --- |
| Planted in retrieved context | 50% | 17% |
| deepset/prompt-injections, test | 100% | 63% |

## Decision

Add `protectai/deberta-v3-base-prompt-injection-v2`, pinned by revision and run with ONNX Runtime.

## Consequences

- No model API calls and no extra cost per request.
- About 700 MB of model to download and keep in memory.
- 1.3% of legitimate corpus chunks are flagged and dropped.
- It is a filter, not a boundary. Decision 3 is what limits the damage.
