from __future__ import annotations

import heapq
import time
from typing import Protocol

import numpy as np
from pydantic import BaseModel


class VectorIndex(Protocol):
    name: str

    def build(self, vectors: np.ndarray) -> None: ...
    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...
    def memory_bytes(self) -> int: ...


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    if x32.ndim == 1:
        x32 = x32[None, :]
    return x32 / np.maximum(np.linalg.norm(x32, axis=1, keepdims=True), 1e-12)


class FlatIndex:
    """Exact brute-force cosine similarity search (100% recall, O(N*d) scan)."""

    name = "Flat"

    def __init__(self) -> None:
        self._vectors = np.empty((0, 0), dtype=np.float32)

    def build(self, vectors: np.ndarray) -> None:
        self._vectors = _normalize_rows(vectors)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = _normalize_rows(query)[0]
        scores = self._vectors @ q
        k_eff = min(k, len(scores))
        top_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
        order = np.argsort(-scores[top_idx])
        top_idx = top_idx[order]
        return top_idx, scores[top_idx]

    def memory_bytes(self) -> int:
        return int(self._vectors.nbytes)


def _kmeans(data: np.ndarray, k: int, iters: int = 8, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = data.shape[0]
    k_eff = max(1, min(k, n))
    init_idx = rng.choice(n, size=k_eff, replace=False)
    centroids = data[init_idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        dists = ((data[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1).astype(np.int32)
        for c in range(k_eff):
            mask = labels == c
            if np.any(mask):
                centroids[c] = data[mask].mean(axis=0)
    return centroids, labels


class IVFIndex:
    """Inverted File Index: partitions vectors into k-means clusters and probes top `nprobe` cells."""

    name = "IVF"

    def __init__(self, nlist: int = 16, nprobe: int = 4, seed: int = 42) -> None:
        self.nlist = nlist
        self.nprobe = nprobe
        self.seed = seed
        self._centroids = np.empty((0, 0), dtype=np.float32)
        self._vectors = np.empty((0, 0), dtype=np.float32)
        self._lists: dict[int, np.ndarray] = {}

    def build(self, vectors: np.ndarray) -> None:
        self._vectors = _normalize_rows(vectors)
        self._centroids, labels = _kmeans(self._vectors, self.nlist, iters=6, seed=self.seed)
        self._lists = {
            c: np.where(labels == c)[0].astype(np.int32) for c in range(len(self._centroids))
        }

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = _normalize_rows(query)[0]
        c_scores = self._centroids @ q
        nprobe = min(self.nprobe, len(self._centroids))
        probe_ids = np.argsort(-c_scores)[:nprobe]
        cand_parts = [self._lists[int(cid)] for cid in probe_ids if len(self._lists[int(cid)]) > 0]
        if not cand_parts:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
        candidates = np.concatenate(cand_parts)
        scores = self._vectors[candidates] @ q
        k_eff = min(k, len(scores))
        top_local = np.argpartition(-scores, k_eff - 1)[:k_eff]
        order = np.argsort(-scores[top_local])
        best_idx = candidates[top_local[order]]
        return best_idx, scores[top_local[order]]

    def memory_bytes(self) -> int:
        list_bytes = sum(arr.nbytes for arr in self._lists.values())
        return int(self._vectors.nbytes + self._centroids.nbytes + list_bytes)


class PQIndex:
    """Product Quantization: compresses each vector into `m` 1-byte subspace codes."""

    name = "PQ"

    def __init__(self, m: int = 8, nsub: int = 16, seed: int = 42) -> None:
        self.m = m
        self.nsub = nsub
        self.seed = seed
        self._codebooks: list[np.ndarray] = []
        self._codes = np.empty((0, 0), dtype=np.uint8)
        self._sub_dim = 0

    def build(self, vectors: np.ndarray) -> None:
        normed = _normalize_rows(vectors)
        n, d = normed.shape
        if d % self.m != 0:
            raise ValueError(f"Vector dim {d} must be divisible by m={self.m}")
        self._sub_dim = d // self.m
        self._codebooks = []
        self._codes = np.zeros((n, self.m), dtype=np.uint8)
        for s in range(self.m):
            sub = normed[:, s * self._sub_dim : (s + 1) * self._sub_dim]
            centroids, labels = _kmeans(sub, self.nsub, iters=6, seed=self.seed + s)
            self._codebooks.append(centroids.astype(np.float32))
            self._codes[:, s] = labels.astype(np.uint8)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = _normalize_rows(query)[0]
        n = self._codes.shape[0]
        # Asymmetric distance / inner product lookup table across subspaces.
        approx_scores = np.zeros(n, dtype=np.float32)
        for s in range(self.m):
            q_sub = q[s * self._sub_dim : (s + 1) * self._sub_dim]
            lut = self._codebooks[s] @ q_sub
            approx_scores += lut[self._codes[:, s]]
        k_eff = min(k, n)
        top_idx = np.argpartition(-approx_scores, k_eff - 1)[:k_eff]
        order = np.argsort(-approx_scores[top_idx])
        top_idx = top_idx[order]
        return top_idx, approx_scores[top_idx]

    def memory_bytes(self) -> int:
        cb_bytes = sum(cb.nbytes for cb in self._codebooks)
        return int(self._codes.nbytes + cb_bytes)


class HNSWIndex:
    """Compact pure-NumPy Navigable Small-World graph (greedy beam search on proximity graph).

    Demonstrates the speed/recall/memory trade-off of graph-based ANN indexes. For multi-million
    vector workloads, swap in `faiss.IndexHNSWFlat` or Qdrant (`--extra rag`).
    """

    name = "HNSW"

    def __init__(self, max_neighbors: int = 12, ef_search: int = 32, seed: int = 42) -> None:
        self.max_neighbors = max_neighbors
        self.ef_search = ef_search
        self.seed = seed
        self._vectors = np.empty((0, 0), dtype=np.float32)
        self._graph: list[list[int]] = []
        self._entry_point = 0

    def build(self, vectors: np.ndarray) -> None:
        self._vectors = _normalize_rows(vectors)
        n = self._vectors.shape[0]
        rng = np.random.default_rng(self.seed)
        self._graph = [[] for _ in range(n)]
        if n == 0:
            return
        self._entry_point = 0
        for i in range(1, n):
            # Sample candidate pool to keep build fast while forming short + long-range edges.
            pool_size = min(i, max(self.max_neighbors * 3, 40))
            candidates = (
                np.arange(i) if i <= pool_size else rng.choice(i, size=pool_size, replace=False)
            )
            sims = self._vectors[candidates] @ self._vectors[i]
            top_local = np.argsort(-sims)[: min(self.max_neighbors, len(candidates))]
            neighbors = [int(candidates[j]) for j in top_local]
            self._graph[i].extend(neighbors)
            for nb in neighbors:
                self._graph[nb].append(i)
                if len(self._graph[nb]) > self.max_neighbors * 2:
                    nb_arr = np.array(self._graph[nb], dtype=np.int32)
                    nb_sims = self._vectors[nb_arr] @ self._vectors[nb]
                    keep = np.argsort(-nb_sims)[: self.max_neighbors]
                    self._graph[nb] = [int(nb_arr[j]) for j in keep]

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = _normalize_rows(query)[0]
        n = len(self._graph)
        if n == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        visited = {self._entry_point}
        ep_score = float(np.dot(self._vectors[self._entry_point], q))
        candidates: list[tuple[float, int]] = [(-ep_score, self._entry_point)]
        results: list[tuple[float, int]] = [(ep_score, self._entry_point)]
        ef = max(self.ef_search, k)

        while candidates:
            neg_s, curr = heapq.heappop(candidates)
            curr_score = -neg_s
            worst_res = results[0][0]
            if len(results) >= ef and curr_score < worst_res:
                break
            for nb in self._graph[curr]:
                if nb in visited:
                    continue
                visited.add(nb)
                s = float(np.dot(self._vectors[nb], q))
                if len(results) < ef or s > results[0][0]:
                    heapq.heappush(candidates, (-s, nb))
                    heapq.heappush(results, (s, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        ranked = sorted(results, key=lambda pair: pair[0], reverse=True)[:k]
        idx = np.array([pair[1] for pair in ranked], dtype=np.int32)
        scores = np.array([pair[0] for pair in ranked], dtype=np.float32)
        return idx, scores

    def memory_bytes(self) -> int:
        # Graph adjacency list overhead (8 bytes/edge approx in Python list of ints).
        edge_bytes = sum(len(adj) for adj in self._graph) * 8
        return int(self._vectors.nbytes + edge_bytes)


class IndexBenchmarkResult(BaseModel):
    index_name: str
    recall_at_k: float
    avg_latency_ms: float
    p95_latency_ms: float
    build_ms: float
    memory_kb: float


def benchmark_vector_indexes(
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
) -> list[IndexBenchmarkResult]:
    """Compare Flat, HNSW, IVF, and PQ on Recall@k, latency, build time, and RAM."""
    flat = FlatIndex()
    t0 = time.perf_counter()
    flat.build(vectors)
    flat_build_ms = (time.perf_counter() - t0) * 1000

    ground_truth = [set(flat.search(q, k)[0].tolist()) for q in queries]
    results: list[IndexBenchmarkResult] = []

    indexes: list[tuple[VectorIndex, float | None]] = [
        (flat, flat_build_ms),
        (HNSWIndex(max_neighbors=12, ef_search=32), None),
        (IVFIndex(nlist=16, nprobe=4), None),
        (PQIndex(m=8, nsub=16), None),
    ]
    for idx, prebuilt_ms in indexes:
        if prebuilt_ms is None:
            tb = time.perf_counter()
            idx.build(vectors)
            build_ms = (time.perf_counter() - tb) * 1000
        else:
            build_ms = prebuilt_ms

        latencies: list[float] = []
        recalls: list[float] = []
        for qi, q in enumerate(queries):
            tq = time.perf_counter()
            ids, _ = idx.search(q, k)
            latencies.append((time.perf_counter() - tq) * 1000)
            gt = ground_truth[qi]
            recalls.append(len(set(ids.tolist()) & gt) / max(1, len(gt)))

        results.append(
            IndexBenchmarkResult(
                index_name=idx.name,
                recall_at_k=round(float(np.mean(recalls)), 4),
                avg_latency_ms=round(float(np.mean(latencies)), 4),
                p95_latency_ms=round(float(np.percentile(latencies, 95)), 4),
                build_ms=round(build_ms, 2),
                memory_kb=round(idx.memory_bytes() / 1024, 2),
            )
        )
    return results
