from __future__ import annotations

from collections.abc import Sequence

from ai_shared import (
    Citation,
    ContextBudget,
    ContextBudgetManager,
    DeterministicMockLLM,
    Document,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    Message,
    ModelAlias,
    Role,
    ScoredChunk,
    SpanKind,
    TokenCounter,
    TraceContext,
)
from pydantic import BaseModel, Field

from enterprise_rag.chunking import get_chunker
from enterprise_rag.constants import (
    DEFAULT_TOP_K,
    MIN_RELEVANCE_SCORE,
    ChunkingStrategyName,
    SearchMode,
)
from enterprise_rag.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider
from enterprise_rag.prompts import ABSTENTION_ANSWER, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from enterprise_rag.retrieval import HybridSearchEngine
from enterprise_rag.vector_indexes import VectorIndex

CITATION_QUOTE_CHARS = 160
MOCK_EVIDENCE_LINES = 2
CONTEXT_HEADER = "Context:\n"
QUESTION_HEADER = "\n\nQuestion:"
EVIDENCE_PREFIX = "["


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    abstained: bool = False
    context_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    dropped_docs: int = 0


def _extractive_mock_handler(request: LLMRequest) -> str:
    user_message = request.messages[-1].content if request.messages else ""
    context = user_message.partition(CONTEXT_HEADER)[2].partition(QUESTION_HEADER)[0]
    evidence = [
        line.strip() for line in context.splitlines() if line.strip().startswith(EVIDENCE_PREFIX)
    ]
    if not evidence:
        return ABSTENTION_ANSWER
    return f"Based on internal documentation: {' '.join(evidence[:MOCK_EVIDENCE_LINES])}"


class EnterpriseRAGPipeline:
    def __init__(
        self,
        documents: Sequence[Document],
        *,
        chunking_strategy: str = ChunkingStrategyName.RECURSIVE,
        embedder: EmbeddingProvider | None = None,
        vector_index: VectorIndex | None = None,
        llm: LLMProvider | None = None,
        context_budget: ContextBudget | None = None,
        min_relevance_score: float = MIN_RELEVANCE_SCORE,
    ) -> None:
        self.embedder = embedder or LocalHashEmbeddingProvider()
        self.counter = TokenCounter()
        self.chunker = get_chunker(chunking_strategy, embedder=self.embedder)
        self.chunks = [chunk for doc in documents for chunk in self.chunker.chunk(doc)]
        self.retriever = HybridSearchEngine(self.chunks, self.embedder, vector_index=vector_index)
        self.llm = llm or DeterministicMockLLM(
            handler=_extractive_mock_handler, counter=self.counter
        )
        self.budget_manager = ContextBudgetManager(budget=context_budget, counter=self.counter)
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
        search_mode: str = SearchMode.HYBRID_RERANK,
        history: Sequence[Message] = (),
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
            messages=[
                Message(role=Role.SYSTEM, content=SYSTEM_PROMPT),
                *packing.kept_history,
                Message(role=Role.USER, content=user_prompt),
            ],
            model=ModelAlias.SMALL,
        )
        response = self._generate(request, trace)
        used_hits = hits[: len(packing.kept_docs)]
        return RAGResponse(
            question=question,
            answer=response.content,
            citations=[
                Citation(
                    doc_id=hit.chunk.doc_id,
                    chunk_id=hit.chunk.id,
                    quote=hit.chunk.text[:CITATION_QUOTE_CHARS],
                    score=hit.score,
                )
                for hit in used_hits
            ],
            retrieved=used_hits,
            context_tokens=packing.context_tokens,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cost_usd=response.cost_usd,
            dropped_docs=packing.dropped_doc_count,
        )
