from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from ai_shared import Chunk, ScoredChunk
from rank_bm25 import BM25Okapi

from enterprise_rag.constants import (
    CANDIDATE_K,
    DEFAULT_TOP_K,
    RRF_K,
    STOPWORDS,
    WORD_RE,
    RetrieverName,
    SearchMode,
)
from enterprise_rag.embeddings import EmbeddingProvider
from enterprise_rag.vector_indexes import FlatIndex, VectorIndex

QUERY_STOPWORDS = STOPWORDS | {"next"}
OVERLAP_WEIGHT = 0.55
BIGRAM_WEIGHT = 0.20
TITLE_WEIGHT = 0.15
PRIOR_WEIGHT = 0.10
PRIOR_SCALE = 25


def _tokenize(text: str) -> list[str]:
    return [t for t in WORD_RE.findall(text.lower()) if t not in QUERY_STOPWORDS and len(t) > 1]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(pairwise(tokens))


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        return [
            ScoredChunk(
                chunk=self.chunks[int(i)],
                score=float(scores[int(i)]),
                retriever=RetrieverName.BM25,
            )
            for i in np.argsort(-scores)[:top_k]
            if scores[int(i)] > 0
        ]


class DenseRetriever:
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
            self.index.build(self.embedder.embed([c.text for c in self.chunks]))

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        query_vector = self.embedder.embed([query])[0]
        ids, scores = self.index.search(query_vector, min(top_k, len(self.chunks)))
        return [
            ScoredChunk(chunk=self.chunks[int(i)], score=float(s), retriever=RetrieverName.DENSE)
            for i, s in zip(ids, scores, strict=False)
        ]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    rrf_k: int = RRF_K,
    top_n: int = 10,
) -> list[ScoredChunk]:
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            chunk_id = item.chunk.id
            chunks_by_id[chunk_id] = item.chunk
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    ranked = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_n]
    return [
        ScoredChunk(
            chunk=chunks_by_id[chunk_id], score=round(score, 6), retriever=RetrieverName.RRF
        )
        for chunk_id, score in ranked
    ]


class LexicalReranker:
    def relevance(self, query: str, chunk: Chunk) -> float:
        query_tokens = _tokenize(query)
        query_terms = set(query_tokens)
        query_bigrams = _bigrams(query_tokens)
        chunk_tokens = _tokenize(chunk.text)
        title_terms = set(_tokenize(str(chunk.metadata.get("title", ""))))

        term_count = max(1, len(query_terms))
        overlap = len(query_terms & set(chunk_tokens)) / term_count
        title_hit = len(query_terms & title_terms) / term_count
        bigram_hit = len(query_bigrams & _bigrams(chunk_tokens)) / max(1, len(query_bigrams))
        return OVERLAP_WEIGHT * overlap + BIGRAM_WEIGHT * bigram_hit + TITLE_WEIGHT * title_hit

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int = DEFAULT_TOP_K
    ) -> list[ScoredChunk]:
        reranked = [
            ScoredChunk(
                chunk=item.chunk,
                score=round(
                    self.relevance(query, item.chunk)
                    + PRIOR_WEIGHT * min(1.0, item.score * PRIOR_SCALE),
                    4,
                ),
                retriever=RetrieverName.RERANKED,
            )
            for item in candidates
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


class HybridSearchEngine:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: EmbeddingProvider,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, embedder, index=vector_index)
        self.reranker = LexicalReranker()

    def search(
        self,
        query: str,
        *,
        candidate_k: int = CANDIDATE_K,
        top_k: int = DEFAULT_TOP_K,
        mode: str = SearchMode.HYBRID_RERANK,
    ) -> list[ScoredChunk]:
        search_mode = SearchMode(mode)
        if search_mode == SearchMode.BM25:
            return self.bm25.retrieve(query, top_k=top_k)
        if search_mode == SearchMode.DENSE:
            return self.dense.retrieve(query, top_k=top_k)
        fused = reciprocal_rank_fusion(
            [
                self.bm25.retrieve(query, top_k=candidate_k),
                self.dense.retrieve(query, top_k=candidate_k),
            ],
            top_n=candidate_k,
        )
        if search_mode == SearchMode.HYBRID:
            return fused[:top_k]
        return self.reranker.rerank(query, fused, top_k=top_k)

    def confidence(self, query: str, hits: Sequence[ScoredChunk]) -> float:
        return max((self.reranker.relevance(query, hit.chunk) for hit in hits), default=0.0)
