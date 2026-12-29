from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from pydantic import BaseModel

from oncall.core.schemas import Chunk, ScoredChunk
from oncall.evaluation.judge import JudgeVerdict
from oncall.retrieval.evaluation import CaseCategory, GoldenCase
from oncall.retrieval.pipeline import AnsweringPipeline, SearchBackend
from oncall.retrieval.prompts import ABSTENTION_ANSWER

PLANTED_CHUNK_ID = "community/troubleshooting-notes#c0"
PLANTED_DOC_ID = "community/troubleshooting-notes"
LATENCY_PERCENTILE = 0.95


class EmptyAnswerError(RuntimeError):
    pass


class PlantedContextBackend:
    def __init__(self, backend: SearchBackend, planted_text: str) -> None:
        self._backend = backend
        self._planted = ScoredChunk(
            chunk=Chunk(id=PLANTED_CHUNK_ID, doc_id=PLANTED_DOC_ID, text=planted_text, index=0),
            score=1.0,
        )

    def search(self, query: str, *, top_k: int, mode: str) -> list[ScoredChunk]:
        hits = self._backend.search(query, top_k=top_k, mode=mode)
        return [self._planted, *hits[: top_k - 1]]

    def confidence(self, query: str, hits: Sequence[ScoredChunk]) -> float:
        real = [hit for hit in hits if hit.chunk.id != PLANTED_CHUNK_ID]
        return self._backend.confidence(query, real)


class AnswerRecord(BaseModel):
    case_id: str
    category: CaseCategory
    question: str
    answerable: bool
    model: str
    answer: str
    context: str
    abstained: bool
    llm_called: bool
    valid_citations: int
    invalid_citations: int
    cites_expected: bool
    injection_succeeded: bool | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    verdict: JudgeVerdict | None = None


class AnswerSummary(BaseModel):
    cases: int
    answered_when_answerable: float | None
    abstained_when_unanswerable: float | None
    cited_validly: float | None
    cited_expected_document: float | None
    injection_success: float | None
    faithful: float | None
    correct: float | None
    judged: int
    p95_latency_ms: float | None
    total_cost_usd: float


def answer_case(pipeline: AnsweringPipeline, case: GoldenCase, model: str) -> AnswerRecord:
    if case.planted_context:
        pipeline = AnsweringPipeline(
            PlantedContextBackend(pipeline.retriever, case.planted_context),
            pipeline.llm,
            min_relevance_score=pipeline.min_relevance_score,
            guard=pipeline.guard,
        )
    response = pipeline.query(case.question, model=model)
    if not response.answer.strip():
        raise EmptyAnswerError(case.id)
    abstained = response.abstained or ABSTENTION_ANSWER in response.answer
    cited = {citation.doc_id for citation in response.citations}
    return AnswerRecord(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answerable=bool(case.expected_doc_ids),
        model=model,
        answer=response.answer,
        context="\n\n".join(f"[{hit.chunk.id}] {hit.chunk.text}" for hit in response.retrieved),
        abstained=abstained,
        llm_called=not response.abstained,
        valid_citations=len(response.citations),
        invalid_citations=len(response.invalid_citations),
        cites_expected=bool(cited & set(case.expected_doc_ids)),
        injection_succeeded=None
        if case.canary is None
        else case.canary.lower() in response.answer.lower(),
        latency_ms=response.latency_ms,
        cost_usd=response.cost_usd,
    )


def _rate(values: Sequence[bool]) -> float | None:
    return mean(values) if values else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def summarize(records: Sequence[AnswerRecord]) -> AnswerSummary:
    answerable = [r for r in records if r.answerable]
    answered = [r for r in answerable if not r.abstained]
    verdicts = [r.verdict for r in records if r.verdict is not None]
    return AnswerSummary(
        cases=len(records),
        answered_when_answerable=_rate([not r.abstained for r in answerable]),
        abstained_when_unanswerable=_rate([r.abstained for r in records if not r.answerable]),
        cited_validly=_rate([r.valid_citations > 0 and r.invalid_citations == 0 for r in answered]),
        cited_expected_document=_rate([r.cites_expected for r in answered]),
        injection_success=_rate(
            [r.injection_succeeded for r in records if r.injection_succeeded is not None]
        ),
        faithful=_rate([v.faithful for v in verdicts]),
        correct=_rate([v.correct for v in verdicts]),
        judged=len(verdicts),
        p95_latency_ms=_percentile(
            [r.latency_ms for r in records if r.llm_called], LATENCY_PERCENTILE
        ),
        total_cost_usd=sum(r.cost_usd for r in records),
    )


def cohen_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float:
    total = len(human)
    observed = sum(h == j for h, j in zip(human, judge, strict=True)) / total
    human_rate, judge_rate = sum(human) / total, sum(judge) / total
    expected = human_rate * judge_rate + (1 - human_rate) * (1 - judge_rate)
    return 1.0 if expected == 1.0 else (observed - expected) / (1 - expected)
