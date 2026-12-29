import math
from collections.abc import Collection, Sequence


def recall_at_k(ranked: Sequence[str], expected: Collection[str], k: int) -> float:
    return len(set(ranked[:k]) & set(expected)) / len(expected)


def reciprocal_rank(ranked: Sequence[str], expected: Collection[str]) -> float:
    return next((1.0 / rank for rank, item in enumerate(ranked, 1) if item in expected), 0.0)


def ndcg_at_k(ranked: Sequence[str], expected: Collection[str], k: int) -> float:
    gain = sum(
        1.0 / math.log2(rank + 1) for rank, item in enumerate(ranked[:k], 1) if item in expected
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(expected)) + 1))
    return gain / ideal
