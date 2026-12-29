from __future__ import annotations

import math
from collections.abc import Sequence

from oncall.core.schemas import Chunk, ScoredChunk
from oncall.retrieval.constants import (
    CANDIDATE_K,
    DEFAULT_TOP_K,
    RRF_K,
    RetrieverName,
    SearchMode,
)
from oncall.retrieval.models import Embedder, Reranker
from oncall.retrieval.store import PgVectorStore


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    rrf_k: int = RRF_K,
    top_n: int = CANDIDATE_K,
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
        ScoredChunk(chunk=chunks_by_id[chunk_id], score=score, retriever=RetrieverName.RRF)
        for chunk_id, score in ranked
    ]


def _passage(chunk: Chunk) -> str:
    return f"{chunk.metadata.get('title', '')}\n{chunk.text}"


class Retriever:
    def __init__(
        self,
        store: PgVectorStore,
        embedder: Embedder,
        reranker: Reranker,
        candidate_k: int = CANDIDATE_K,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidate_k = candidate_k

    def search(
        self, query: str, *, top_k: int = DEFAULT_TOP_K, mode: str = SearchMode.HYBRID
    ) -> list[ScoredChunk]:
        search_mode = SearchMode(mode)
        if search_mode == SearchMode.LEXICAL:
            return self.store.search_lexical(query, top_k)
        if search_mode == SearchMode.DENSE:
            return self.store.search_dense(self.embedder.embed_query(query), top_k)
        candidate_k = max(self.candidate_k, top_k)
        fused = reciprocal_rank_fusion(
            [
                self.store.search_lexical(query, candidate_k),
                self.store.search_dense(self.embedder.embed_query(query), candidate_k),
            ],
            top_n=candidate_k,
        )
        if search_mode == SearchMode.HYBRID:
            return fused[:top_k]
        return self.rerank(query, fused)[:top_k]

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.reranker.score(query, [_passage(item.chunk) for item in candidates])
        reranked = [
            ScoredChunk(chunk=item.chunk, score=score, retriever=RetrieverName.RERANKED)
            for item, score in zip(candidates, scores, strict=True)
        ]
        return sorted(reranked, key=lambda item: item.score, reverse=True)

    def confidence(self, query: str, hits: Sequence[ScoredChunk]) -> float:
        if not hits:
            return 0.0
        if all(hit.retriever == RetrieverName.RERANKED for hit in hits):
            best = max(hit.score for hit in hits)
        else:
            best = self.rerank(query, hits)[0].score
        return 1.0 / (1.0 + math.exp(-best))
