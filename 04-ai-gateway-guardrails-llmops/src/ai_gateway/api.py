from __future__ import annotations

from ai_shared import Message, get_live_llm
from fastapi import FastAPI
from pydantic import BaseModel

from ai_gateway.gateway import AIGateway, GatewayResponse

app = FastAPI(title="AI Gateway & Guardrails Service", version="0.1.0")
_gateway = AIGateway(llm=get_live_llm())


class ChatRequest(BaseModel):
    messages: list[Message]
    untrusted_context: str | None = None
    use_cache: bool = True
    use_routing: bool = True
    use_trimming: bool = True


class BatchEnqueueRequest(BaseModel):
    job_id: str
    query: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat", response_model=GatewayResponse)
def chat(req: ChatRequest) -> GatewayResponse:
    return _gateway.handle(
        req.messages,
        untrusted_context=req.untrusted_context,
        use_cache=req.use_cache,
        use_routing=req.use_routing,
        use_trimming=req.use_trimming,
    )


@app.post("/v1/batch")
def enqueue_batch(req: BatchEnqueueRequest) -> dict[str, int | str]:
    depth = _gateway.batch_queue.enqueue(req.job_id, req.query)
    return {"status": "queued", "queue_depth": depth}


@app.get("/v1/metrics")
def metrics() -> dict:
    return _gateway.metrics()


@app.get("/v1/traces/{trace_id}")
def get_trace(trace_id: str) -> dict:
    spans = _gateway.tracer.by_trace(trace_id)
    return {"trace_id": trace_id, "spans": [s.model_dump() for s in spans]}
