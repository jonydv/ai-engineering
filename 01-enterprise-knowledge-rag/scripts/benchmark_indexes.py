"""Benchmark Flat, HNSW, IVF, and PQ vector indexes on Recall@10, latency, and RAM."""

from __future__ import annotations

import numpy as np
from enterprise_rag.vector_indexes import benchmark_vector_indexes


def main() -> None:
    rng = np.random.default_rng(7)
    n_docs, n_queries, dim = 2000, 100, 128
    # Clustered synthetic embeddings mirror real semantic vector distributions better than uniform noise.
    centers = rng.normal(size=(20, dim)).astype(np.float32)
    doc_cluster = rng.integers(0, len(centers), size=n_docs)
    vectors = centers[doc_cluster] + 0.35 * rng.normal(size=(n_docs, dim)).astype(np.float32)
    q_cluster = rng.integers(0, len(centers), size=n_queries)
    queries = centers[q_cluster] + 0.35 * rng.normal(size=(n_queries, dim)).astype(np.float32)

    results = benchmark_vector_indexes(vectors, queries, k=10)
    print(f"\nVector Index Benchmark ({n_docs} vectors, dim={dim}, {n_queries} queries, k=10)")
    print("-" * 76)
    print(f"{'Index':<8} {'Recall@10':>10} {'Avg ms':>10} {'P95 ms':>10} {'Build ms':>10} {'RAM (KB)':>12}")
    print("-" * 76)
    for r in results:
        print(
            f"{r.index_name:<8} {r.recall_at_k:>10.4f} {r.avg_latency_ms:>10.4f} "
            f"{r.p95_latency_ms:>10.4f} {r.build_ms:>10.2f} {r.memory_kb:>12.2f}"
        )


if __name__ == "__main__":
    main()
