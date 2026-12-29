from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from oncall.core.constants import ModelAlias, Role
from oncall.core.schemas import Citation, Message, ScoredChunk
from oncall.core.tokens import ContextBudget, ContextBudgetManager, TokenCounter
from oncall.core.tracing import NullTracer, SpanKind, Tracer
from oncall.gateway.guardrails import InjectionGuard
from oncall.llm.client import LLMProvider, LLMRequest
from oncall.retrieval.constants import DEFAULT_TOP_K, MIN_RELEVANCE_SCORE, SearchMode
from oncall.retrieval.prompts import ABSTENTION_ANSWER, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

CITATION_QUOTE_CHARS = 160
_DELIMITER_RE = re.compile(r"</?\s*snippets\s*>", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[([^\[\]\s]+#c\d+)\]")


class SearchBackend(Protocol):
    def search(self, query: str, *, top_k: int, mode: str) -> list[ScoredChunk]: ...

    def confidence(self, query: str, hits: Sequence[ScoredChunk]) -> float: ...


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    abstained: bool = False
    context_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    dropped_docs: int = 0
    model: str = ""
    latency_ms: float = 0.0
    quarantined: list[str] = Field(default_factory=list)
    trace_id: str = ""


class PreparedQuery(BaseModel):
    request: LLMRequest | None
    hits: list[ScoredChunk]
    quarantined: list[str]
    context_tokens: int = 0
    dropped_docs: int = 0


def verify_citations(answer: str, hits: Sequence[ScoredChunk]) -> tuple[list[Citation], list[str]]:
    hits_by_id = {hit.chunk.id: hit for hit in hits}
    cited = dict.fromkeys(_CITATION_RE.findall(answer))
    valid = [
        Citation(
            doc_id=hits_by_id[chunk_id].chunk.doc_id,
            chunk_id=chunk_id,
            quote=hits_by_id[chunk_id].chunk.text[:CITATION_QUOTE_CHARS],
            score=hits_by_id[chunk_id].score,
        )
        for chunk_id in cited
        if chunk_id in hits_by_id
    ]
    return valid, [chunk_id for chunk_id in cited if chunk_id not in hits_by_id]


class AnsweringPipeline:
    def __init__(
        self,
        retriever: SearchBackend,
        llm: LLMProvider,
        *,
        context_budget: ContextBudget | None = None,
        min_relevance_score: float = MIN_RELEVANCE_SCORE,
        guard: InjectionGuard | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.budget_manager = ContextBudgetManager(budget=context_budget, counter=TokenCounter())
        self.min_relevance_score = min_relevance_score
        self.guard = guard
        self.tracer = tracer or NullTracer()

    def _retrieve(self, question: str, top_k: int, search_mode: str) -> list[ScoredChunk]:
        with self.tracer.span(
            "retrieve", SpanKind.RETRIEVER, input=question, metadata={"mode": str(search_mode)}
        ) as span:
            hits = self.retriever.search(question, top_k=top_k, mode=search_mode)
            span.update(output=[hit.chunk.id for hit in hits])
        return hits

    def _screen(self, hits: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
        if self.guard is None or not hits:
            return hits, []
        with self.tracer.span("guardrail_context", SpanKind.GUARDRAIL) as span:
            flags = self.guard.flags([hit.chunk.text for hit in hits])
            quarantined = [hit.chunk.id for hit, bad in zip(hits, flags, strict=True) if bad]
            span.update(output=quarantined)
        return [hit for hit, bad in zip(hits, flags, strict=True) if not bad], quarantined

    def prepare(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        search_mode: str = SearchMode.HYBRID,
        history: Sequence[Message] = (),
        model: str = ModelAlias.SMALL,
    ) -> PreparedQuery:
        hits, quarantined = self._screen(self._retrieve(question, top_k, search_mode))
        if self.retriever.confidence(question, hits) < self.min_relevance_score:
            return PreparedQuery(request=None, hits=hits, quarantined=quarantined)

        packing = self.budget_manager.pack(
            system_prompt=SYSTEM_PROMPT,
            user_question=question,
            history=history,
            retrieved_docs=[
                f"[{hit.chunk.id}] {_DELIMITER_RE.sub('', hit.chunk.text)}" for hit in hits
            ],
        )
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context="\n".join(packing.kept_docs), question=question
        )
        request = LLMRequest(
            model=model,
            messages=[
                Message(role=Role.SYSTEM, content=SYSTEM_PROMPT),
                *packing.kept_history,
                Message(role=Role.USER, content=user_prompt),
            ],
        )
        return PreparedQuery(
            request=request,
            hits=hits[: len(packing.kept_docs)],
            quarantined=quarantined,
            context_tokens=packing.context_tokens,
            dropped_docs=packing.dropped_doc_count,
        )

    def query(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        search_mode: str = SearchMode.HYBRID,
        history: Sequence[Message] = (),
        model: str = ModelAlias.SMALL,
    ) -> RAGResponse:
        with self.tracer.span("answer_question", SpanKind.REQUEST, input=question) as span:
            prepared = self.prepare(
                question,
                top_k=top_k,
                search_mode=search_mode,
                history=history,
                model=model,
            )
            if prepared.request is None:
                span.update(output=ABSTENTION_ANSWER)
                return RAGResponse(
                    question=question,
                    answer=ABSTENTION_ANSWER,
                    retrieved=prepared.hits,
                    quarantined=prepared.quarantined,
                    abstained=True,
                    trace_id=span.trace_id,
                )
            response = self.llm.generate(prepared.request)
            citations, invalid = verify_citations(response.content, prepared.hits)
            span.update(output=response.content)
            return RAGResponse(
                question=question,
                answer=response.content,
                citations=citations,
                invalid_citations=invalid,
                retrieved=prepared.hits,
                quarantined=prepared.quarantined,
                context_tokens=prepared.context_tokens,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost_usd=response.cost_usd,
                dropped_docs=prepared.dropped_docs,
                model=response.model,
                latency_ms=response.latency_ms,
                trace_id=span.trace_id,
            )


def stream_answer(
    prepared: PreparedQuery,
    stream: Callable[[LLMRequest, str], Iterator[str]],
    trace_id: str,
) -> Iterator[str]:
    if prepared.request is None:
        yield ABSTENTION_ANSWER
        return
    yield from stream(prepared.request, trace_id)
