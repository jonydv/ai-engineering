# 2. Store vectors in PostgreSQL and split by headings

## Context

The first version had its own HNSW index in NumPy. It had one layer, a recall of 0.70 and was about 13 times slower than brute force. It also had a semantic splitter.

| Splitter | Chunks | Dense recall@5 | Hybrid nDCG@10 |
| --- | --- | --- | --- |
| Recursive by headings | 3,572 | 0.817 | 0.718 |
| Fixed windows | 2,214 | 0.792 | 0.690 |
| Semantic | 26,041 | 0.692 | 0.643 |

## Decision

pgvector with an HNSW index, PostgreSQL full-text search in the same table, and the recursive splitter. The custom indexes and the semantic splitter were deleted.

## Consequences

- One database for vectors, text, agent checkpoints and usage.
- Recursive and fixed splitting are within noise of each other. The recursive one keeps sections together.
