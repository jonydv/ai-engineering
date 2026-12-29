from __future__ import annotations

from ai_shared import TraceRecorder, get_live_llm
from fastapi import FastAPI
from pydantic import BaseModel

from enterprise_rag.corpus import load_sample_enterprise_corpus
from enterprise_rag.pipeline import EnterpriseRAGPipeline, RAGResponse

app = FastAPI(title="Enterprise Knowledge RAG API", version="0.1.0")
_pipeline = EnterpriseRAGPipeline(
    load_sample_enterprise_corpus(),
    chunking_strategy="recursive",
    llm=get_live_llm(),
)
_tracer = TraceRecorder()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    search_mode: str = "hybrid_rerank"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "chunks_indexed": str(len(_pipeline.chunks))}


@app.post("/query", response_model=RAGResponse)
def query_knowledge_base(req: QueryRequest) -> RAGResponse:
    trace = _tracer.new_trace()
    with trace.span("rag_request"):
        return _pipeline.query(req.question, top_k=req.top_k, search_mode=req.search_mode, trace=trace)
