# 1. Rank with hybrid search, not with the cross-encoder

## Context

Full-text search, dense search, reciprocal rank fusion and a cross-encoder over the fused candidates were measured on the golden set.

| Mode | recall@5 | MRR | nDCG@10 | Latency |
| --- | --- | --- | --- | --- |
| Dense | 0.825 | 0.696 | 0.728 | 9 ms |
| Hybrid | 0.781 | 0.710 | 0.724 | 28 ms |
| Hybrid and cross-encoder | 0.794 | 0.703 | 0.718 | 836 ms |

## Decision

Hybrid is the default. The cross-encoder only scores the top results to decide whether to abstain.

## Consequences

- Thirty times less latency per query than reranking.
- Dense search has better recall@5 than hybrid. With 80 answerable questions that is a handful of cases, so this is worth measuring again when the golden set grows.
