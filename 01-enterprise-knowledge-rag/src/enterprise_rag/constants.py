import re
from enum import StrEnum

WORD_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "to",
        "of",
        "for",
        "and",
        "or",
        "what",
        "how",
        "when",
        "where",
        "which",
        "who",
        "why",
        "do",
        "does",
        "should",
        "can",
        "i",
        "we",
        "it",
        "this",
        "that",
        "with",
        "from",
        "by",
        "as",
        "at",
        "be",
        "if",
    ]
)


class SearchMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class ChunkingStrategyName(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class RetrieverName(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    RRF = "rrf"
    RERANKED = "reranked"


DEFAULT_TOP_K = 4
CANDIDATE_K = 12
RRF_K = 60
MIN_RELEVANCE_SCORE = 0.05
