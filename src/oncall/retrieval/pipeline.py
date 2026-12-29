from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from oncall.core.constants import ModelAlias, Role, SpanKind
from oncall.core.schemas import Citation, Message, ScoredChunk
from oncall.core.telemetry import TraceContext
from oncall.core.tokens import ContextBudget, ContextBudgetManager, TokenCounter
from oncall.llm.client import LLMProvider, LLMRequest, LLMResponse
from oncall.retrieval.constants import DEFAULT_TOP_K, MIN_RELEVANCE_SCORE, SearchMode
from oncall.retrieval.prompts import ABSTENTION_ANSWER, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

CITATION_QUOTE_CHARS = 160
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
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.budget_manager = ContextBudgetManager(budget=context_budget, counter=TokenCounter())
        self.min_relevance_score = min_relevance_score

    def _retrieve(
        self, question: str, top_k: int, search_mode: str, trace: TraceContext | None
    ) -> list[ScoredChunk]:
        if trace is None:
            return self.retriever.search(question, top_k=top_k, mode=search_mode)
        with trace.span("retrieve", kind=SpanKind.RETRIEVER, mode=search_mode, top_k=top_k) as span:
            hits = self.retriever.search(question, top_k=top_k, mode=search_mode)
            span.attributes["hits"] = len(hits)
        return hits

    def _generate(self, request: LLMRequest, trace: TraceContext | None) -> LLMResponse:
        if trace is None:
            return self.llm.generate(request)
        with trace.span("llm_generate", kind=SpanKind.LLM, model=request.model) as span:
            response = self.llm.generate(request)
            span.prompt_tokens = response.prompt_tokens
            span.completion_tokens = response.completion_tokens
            span.cost_usd = response.cost_usd
        return response

    def query(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        search_mode: str = SearchMode.HYBRID,
        history: Sequence[Message] = (),
        model: str = ModelAlias.SMALL,
        trace: TraceContext | None = None,
    ) -> RAGResponse:
        hits = self._retrieve(question, top_k, search_mode, trace)
        if self.retriever.confidence(question, hits) < self.min_relevance_score:
            return RAGResponse(
                question=question, answer=ABSTENTION_ANSWER, retrieved=hits, abstained=True
            )

        packing = self.budget_manager.pack(
            system_prompt=SYSTEM_PROMPT,
            user_question=question,
            history=history,
            retrieved_docs=[f"[{hit.chunk.id}] {hit.chunk.text}" for hit in hits],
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
        response = self._generate(request, trace)
        used_hits = hits[: len(packing.kept_docs)]
        citations, invalid = verify_citations(response.content, used_hits)
        return RAGResponse(
            question=question,
            answer=response.content,
            citations=citations,
            invalid_citations=invalid,
            retrieved=used_hits,
            context_tokens=packing.context_tokens,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cost_usd=response.cost_usd,
            dropped_docs=packing.dropped_doc_count,
            model=response.model,
            latency_ms=response.latency_ms,
        )
