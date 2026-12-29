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
    Message,
    ScoredChunk,
    TokenCounter,
    TraceContext,
)
from pydantic import BaseModel, Field

from enterprise_rag.chunking import get_chunker
from enterprise_rag.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider
from enterprise_rag.retrieval import HybridSearchEngine
from enterprise_rag.vector_indexes import VectorIndex

SYSTEM_PROMPT = (
    "You are an enterprise engineering knowledge assistant. Answer ONLY using the provided "
    "context snippets. Cite sources inline as [doc_id#chunk_id]. If the context does not contain "
    "enough evidence to answer, explicitly say you do not have enough information."
)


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


def _grounded_mock_handler(request: LLMRequest) -> str:
    """Builds a grounded extractive answer with inline citations from the packed context."""
    user_msg = request.messages[-1].content if request.messages else ""
    context_block = ""
    if "Context:\n" in user_msg:
        context_block = user_msg.split("Context:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    lines = [line.strip() for line in context_block.splitlines() if line.strip().startswith("[")]
    if not lines:
        return "I do not have enough evidence in the indexed knowledge base to answer this."
    # Cite top 2 evidence passages directly to stay faithful.
    summary = " ".join(lines[:2])
    return f"Based on internal documentation: {summary}"


class EnterpriseRAGPipeline:
    """Production-style RAG pipeline: Chunk -> Embed -> Hybrid Search -> Rerank -> Pack -> Generate."""

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        chunking_strategy: str = "recursive",
        embedder: EmbeddingProvider | None = None,
        vector_index: VectorIndex | None = None,
        llm: LLMProvider | None = None,
        context_budget: ContextBudget | None = None,
        min_relevance_score: float = 0.12,
    ) -> None:
        self.embedder = embedder or LocalHashEmbeddingProvider()
        self.counter = TokenCounter()
        self.chunker = get_chunker(chunking_strategy, embedder=self.embedder)
        self.chunks = [ch for doc in documents for ch in self.chunker.chunk(doc)]
        self.retriever = HybridSearchEngine(self.chunks, self.embedder, vector_index=vector_index)
        self.llm = llm or DeterministicMockLLM(handler=_grounded_mock_handler, counter=self.counter)
        self.budget_manager = ContextBudgetManager(budget=context_budget, counter=self.counter)
        self.min_relevance_score = min_relevance_score

    def query(
        self,
        question: str,
        *,
        top_k: int = 4,
        search_mode: str = "hybrid_rerank",
        history: Sequence[Message] = (),
        trace: TraceContext | None = None,
    ) -> RAGResponse:
        def _run_retrieve() -> list[ScoredChunk]:
            return self.retriever.search(question, top_k=top_k, mode=search_mode)

        if trace is not None:
            with trace.span("retrieve", kind="retriever", mode=search_mode, top_k=top_k) as sp:
                hits = _run_retrieve()
                sp.attributes["hits"] = len(hits)
        else:
            hits = _run_retrieve()

        # Abstain early if retrieval confidence is too low (reduces hallucinations).
        if not hits or hits[0].score < self.min_relevance_score:
            return RAGResponse(
                question=question,
                answer="I do not have enough information in the knowledge base to answer this reliably.",
                retrieved=hits,
                abstained=True,
            )

        formatted_docs = [f"[{h.chunk.id}] {h.chunk.text}" for h in hits]
        packing = self.budget_manager.pack(
            system_prompt=SYSTEM_PROMPT,
            user_question=question,
            history=history,
            retrieved_docs=formatted_docs,
        )

        context_text = "\n".join(packing.kept_docs)
        messages: list[Message] = [
            Message(role="system", content=SYSTEM_PROMPT),
            *packing.kept_history,
            Message(role="user", content=f"Context:\n{context_text}\n\nQuestion: {question}"),
        ]

        llm_req = LLMRequest(messages=messages, model="small-fast", temperature=0.0, max_tokens=512)
        if trace is not None:
            with trace.span("llm_generate", kind="llm", model=llm_req.model) as sp:
                llm_resp = self.llm.generate(llm_req)
                sp.prompt_tokens = llm_resp.prompt_tokens
                sp.completion_tokens = llm_resp.completion_tokens
                sp.cost_usd = llm_resp.cost_usd
        else:
            llm_resp = self.llm.generate(llm_req)

        kept_count = len(packing.kept_docs)
        citations = [
            Citation(
                doc_id=h.chunk.doc_id,
                chunk_id=h.chunk.id,
                quote=h.chunk.text[:160],
                score=h.score,
            )
            for h in hits[:kept_count]
        ]
        return RAGResponse(
            question=question,
            answer=llm_resp.content,
            citations=citations,
            retrieved=hits[:kept_count],
            abstained=False,
            context_tokens=packing.context_tokens,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            cost_usd=llm_resp.cost_usd,
            dropped_docs=packing.dropped_doc_count,
        )
