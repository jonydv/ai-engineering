from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ai_shared import TraceRecorder, get_live_llm
from fastapi import FastAPI, Request
from pydantic import BaseModel

from enterprise_rag.constants import DEFAULT_TOP_K, ChunkingStrategyName, SearchMode
from enterprise_rag.corpus import load_sample_enterprise_corpus
from enterprise_rag.pipeline import EnterpriseRAGPipeline, RAGResponse


class QueryRequest(BaseModel):
    question: str
    top_k: int = DEFAULT_TOP_K
    search_mode: SearchMode = SearchMode.HYBRID_RERANK


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.pipeline = EnterpriseRAGPipeline(
        load_sample_enterprise_corpus(),
        chunking_strategy=ChunkingStrategyName.RECURSIVE,
        llm=get_live_llm(),
    )
    app.state.tracer = TraceRecorder()
    yield


app = FastAPI(title="Knowledge RAG API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "chunks_indexed": str(len(request.app.state.pipeline.chunks))}


@app.post("/query", response_model=RAGResponse)
def query_knowledge_base(body: QueryRequest, request: Request) -> RAGResponse:
    pipeline: EnterpriseRAGPipeline = request.app.state.pipeline
    trace = request.app.state.tracer.new_trace()
    with trace.span("rag_request"):
        return pipeline.query(
            body.question, top_k=body.top_k, search_mode=body.search_mode, trace=trace
        )
