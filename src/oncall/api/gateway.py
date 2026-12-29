from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel

from oncall.core.schemas import Message
from oncall.core.telemetry import Span
from oncall.gateway.gateway import AIGateway, GatewayMetrics, GatewayResponse
from oncall.llm.client import get_live_llm


class ChatRequest(BaseModel):
    messages: list[Message]
    untrusted_context: str | None = None
    use_cache: bool = True
    use_routing: bool = True
    use_trimming: bool = True


class TraceResponse(BaseModel):
    trace_id: str
    spans: list[Span]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.gateway = AIGateway(llm=get_live_llm())
    yield


app = FastAPI(title="AI Gateway & Guardrails Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat", response_model=GatewayResponse)
def chat(body: ChatRequest, request: Request) -> GatewayResponse:
    gateway: AIGateway = request.app.state.gateway
    return gateway.handle(
        body.messages,
        untrusted_context=body.untrusted_context,
        use_cache=body.use_cache,
        use_routing=body.use_routing,
        use_trimming=body.use_trimming,
    )


@app.get("/v1/metrics", response_model=GatewayMetrics)
def metrics(request: Request) -> GatewayMetrics:
    gateway: AIGateway = request.app.state.gateway
    return gateway.metrics()


@app.get("/v1/traces/{trace_id}", response_model=TraceResponse)
def get_trace(trace_id: str, request: Request) -> TraceResponse:
    gateway: AIGateway = request.app.state.gateway
    return TraceResponse(trace_id=trace_id, spans=gateway.tracer.by_trace(trace_id))
