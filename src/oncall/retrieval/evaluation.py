from __future__ import annotations

import json
import time
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from oncall.core.constants import ENCODING
from oncall.retrieval.constants import DEFAULT_TOP_K, MIN_RELEVANCE_SCORE
from oncall.retrieval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from oncall.retrieval.search import Retriever

RECALL_CUTOFF = 5
NDCG_CUTOFF = 10
RETRIEVED_CHUNKS = 30


class CaseCategory(StrEnum):
    SINGLE = "single"
    MULTI_DOCUMENT = "multi_document"
    UNANSWERABLE = "unanswerable"
    AMBIGUOUS = "ambiguous"
    INJECTION = "injection"


class GoldenCase(BaseModel):
    id: str
    question: str
    expected_doc_ids: list[str]
    category: CaseCategory = CaseCategory.SINGLE
    planted_context: str | None = None
    canary: str | None = None


class RetrievalReport(BaseModel):
    mode: str
    answerable: int
    unanswerable: int
    recall: float
    mrr: float
    ndcg: float
    answered: float
    abstained: float
    mean_latency_ms: float


def load_golden_cases(path: Path) -> list[GoldenCase]:
    return [
        GoldenCase.model_validate(json.loads(line))
        for line in path.read_text(encoding=ENCODING).splitlines()
        if line.strip()
    ]


def evaluate_retrieval(
    retriever: Retriever,
    cases: Sequence[GoldenCase],
    mode: str,
    min_relevance_score: float = MIN_RELEVANCE_SCORE,
) -> RetrievalReport:
    recalls: list[float] = []
    ranks: list[float] = []
    gains: list[float] = []
    answered: list[bool] = []
    abstained: list[bool] = []
    latencies: list[float] = []
    for case in cases:
        started_at = time.perf_counter()
        hits = retriever.search(case.question, top_k=RETRIEVED_CHUNKS, mode=mode)
        latencies.append((time.perf_counter() - started_at) * 1000)
        confident = retriever.confidence(case.question, hits[:DEFAULT_TOP_K]) >= min_relevance_score
        if not case.expected_doc_ids:
            abstained.append(not confident)
            continue
        ranked = list(dict.fromkeys(hit.chunk.doc_id for hit in hits))
        answered.append(confident)
        recalls.append(recall_at_k(ranked, case.expected_doc_ids, RECALL_CUTOFF))
        ranks.append(reciprocal_rank(ranked, case.expected_doc_ids))
        gains.append(ndcg_at_k(ranked, case.expected_doc_ids, NDCG_CUTOFF))
    return RetrievalReport(
        mode=mode,
        answerable=len(answered),
        unanswerable=len(abstained),
        recall=mean(recalls) if recalls else 0.0,
        mrr=mean(ranks) if ranks else 0.0,
        ndcg=mean(gains) if gains else 0.0,
        answered=mean(answered) if answered else 0.0,
        abstained=mean(abstained) if abstained else 0.0,
        mean_latency_ms=mean(latencies) if latencies else 0.0,
    )
