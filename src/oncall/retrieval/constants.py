from enum import StrEnum


class SearchMode(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class ChunkingStrategyName(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


class RetrieverName(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    RRF = "rrf"
    RERANKED = "reranked"


DEFAULT_TOP_K = 4
CANDIDATE_K = 20
RRF_K = 60
MIN_RELEVANCE_SCORE = 0.02
