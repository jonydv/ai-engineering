from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from ai_shared import Chunk, ScoredChunk
from rank_bm25 import BM25Okapi

from enterprise_rag.embeddings import EmbeddingProvider
from enterprise_rag.vector_indexes import FlatIndex, VectorIndex

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "to", "of", "for", "and", "or",
    "what", "how", "when", "where", "which", "who", "why", "do", "does", "should", "can", "i",
    "we", "it", "this", "that", "with", "from", "by", "as", "at", "be", "if", "next",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25Retriever:
    """Sparse lexical retriever ideal for exact error codes, IDs, flags, and acronyms."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        if not self._bm25 or not self.chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        top_idx = np.argsort(-scores)[: min(top_k, len(scores))]
        return [
            ScoredChunk(chunk=self.chunks[int(i)], score=float(scores[int(i)]), retriever="bm25")
            for i in top_idx
            if scores[int(i)] > 0
        ]


class DenseRetriever:
    """Semantic vector retriever built on any EmbeddingProvider + VectorIndex."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: EmbeddingProvider,
        index: VectorIndex | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.index: VectorIndex = index or FlatIndex()
        if self.chunks:
            vectors = self.embedder.embed([c.text for c in self.chunks])
            self.index.build(vectors)

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        q_vec = self.embedder.embed([query])[0]
        ids, scores = self.index.search(q_vec, min(top_k, len(self.chunks)))
        return [
            ScoredChunk(chunk=self.chunks[int(i)], score=float(s), retriever="dense")
            for i, s in zip(ids, scores, strict=False)
        ]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    rrf_k: int = 60,
    top_n: int = 10,
) -> list[ScoredChunk]:
    """Combine heterogeneous ranked lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum(1 / (rrf_k + rank(d))), avoiding fragile raw-score normalization between BM25
    and cosine similarity.
    """
    fused_scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.id
            chunk_map[cid] = item.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_n]
    return [
        ScoredChunk(chunk=chunk_map[cid], score=round(score, 6), retriever="rrf")
        for cid, score in ranked
    ]


class CrossEncoderReranker:
    """Lightweight query-passage interaction reranker for zero-API deterministic demos.

    Scores exact term coverage, phrase proximity, and title match on top of RRF candidates.
    Swap with `sentence_transformers.CrossEncoder` in production (`--extra rag`).
    """

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        q_tokens = _tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        reranked: list[ScoredChunk] = []

        for item in candidates:
            c_tokens = _tokenize(item.chunk.text)
            c_set = set(c_tokens)
            title_tokens = set(_tokenize(str(item.chunk.metadata.get("title", ""))))
            c_bigrams = set(zip(c_tokens, c_tokens[1:], strict=False))

            overlap = len(q_set & c_set) / max(1, len(q_set))
            bigram_hit = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            title_hit = len(q_set & title_tokens) / max(1, len(q_set))
            # Combine cross-interaction features with the prior RRF rank score.
            score = 0.55 * overlap + 0.20 * bigram_hit + 0.15 * title_hit + 0.10 * min(1.0, item.score * 25)
            reranked.append(
                ScoredChunk(chunk=item.chunk, score=round(float(score), 4), retriever="reranked")
            )

        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_k]


class HybridSearchEngine:
    """BM25 + Dense Vector -> RRF Fusion -> Cross-Encoder Rerank."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: EmbeddingProvider,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, embedder, index=vector_index)
        self.reranker = CrossEncoderReranker()

    def search(
        self,
        query: str,
        *,
        candidate_k: int = 12,
        top_k: int = 4,
        mode: str = "hybrid_rerank",
    ) -> list[ScoredChunk]:
        if mode == "bm25":
            return self.bm25.retrieve(query, top_k=top_k)
        if mode == "dense":
            return self.dense.retrieve(query, top_k=top_k)
        bm25_res = self.bm25.retrieve(query, top_k=candidate_k)
        dense_res = self.dense.retrieve(query, top_k=candidate_k)
        fused = reciprocal_rank_fusion([bm25_res, dense_res], top_n=candidate_k)
        if mode == "hybrid":
            return fused[:top_k]
        return self.reranker.rerank(query, fused, top_k=top_k)
