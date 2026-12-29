from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from oncall.core.settings import Settings
from oncall.core.telemetry import TraceRecorder
from oncall.llm.client import get_live_llm
from oncall.retrieval.constants import DEFAULT_TOP_K, SearchMode
from oncall.retrieval.factory import build_retriever
from oncall.retrieval.pipeline import AnsweringPipeline, RAGResponse
from oncall.retrieval.store import PgVectorStore

MAX_TOP_K = 20


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    search_mode: SearchMode = SearchMode.HYBRID


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    llm = get_live_llm(settings)
    retriever = build_retriever(settings)
    app.state.pipeline = AnsweringPipeline(retriever, llm)
    app.state.store = retriever.store
    app.state.tracer = TraceRecorder()
    yield
    retriever.store.close()


app = FastAPI(title="On-call Knowledge API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    store: PgVectorStore = request.app.state.store
    return {"status": "ok", "chunks_indexed": str(store.chunk_count())}


@app.post("/query", response_model=RAGResponse)
def query_knowledge_base(body: QueryRequest, request: Request) -> RAGResponse:
    pipeline: AnsweringPipeline = request.app.state.pipeline
    trace = request.app.state.tracer.new_trace()
    with trace.span("rag_request"):
        return pipeline.query(
            body.question, top_k=body.top_k, search_mode=body.search_mode, trace=trace
        )
