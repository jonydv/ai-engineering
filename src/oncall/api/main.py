from __future__ import annotations

import json
import logging
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import AbstractContextManager, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError, RateLimitError
from pydantic import BaseModel, Field

from oncall.agent.graph import IncidentAgent
from oncall.agent.runner import NothingToApproveError, Progress, resume, start
from oncall.agent.toolbox import open_toolbox
from oncall.api.rate_limit import RateLimiter
from oncall.api.services import Services, open_services
from oncall.core.settings import Settings
from oncall.core.tracing import SpanKind
from oncall.environment.models import Incident
from oncall.environment.scenarios import generate_incidents
from oncall.gateway.constants import BLOCKED_DETAIL
from oncall.gateway.gateway import BudgetExceededError, GatewayMetrics
from oncall.mcp_server.server import build_server
from oncall.retrieval.constants import DEFAULT_TOP_K, SearchMode
from oncall.retrieval.pipeline import RAGResponse, stream_answer, verify_citations

MAX_TOP_K = 20
MAX_QUESTION_CHARS = 2000
THREAD_SEPARATOR = ":"
FEEDBACK_SCORE = "user_feedback"
SSE_MEDIA_TYPE = "text/event-stream"
PROVIDER_ERROR = "The model provider failed. Try again later."
PROVIDER_LIMITED = "The model provider is rate limiting this key. Try again later."
STATIC_DIR = Path(__file__).parent / "static"
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    search_mode: SearchMode = SearchMode.HYBRID


class InvestigationRequest(BaseModel):
    incident_id: str


class ApprovalRequest(BaseModel):
    approved: bool


class FeedbackRequest(BaseModel):
    trace_id: str = Field(min_length=1)
    helpful: bool
    comment: str | None = Field(default=None, max_length=MAX_QUESTION_CHARS)


class IncidentSummary(BaseModel):
    id: str
    alert: str


class Investigation(BaseModel):
    thread_id: str
    steps: int
    tools_used: list[str]
    pending_approval: dict[str, Any] | None
    report: dict[str, Any] | None
    stop_reason: str | None


logger = logging.getLogger(__name__)
INCIDENTS: dict[str, Incident] = {incident.id: incident for incident in generate_incidents()}


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def authorize(
    request: Request,
    services: ServicesDep,
    x_api_key: Annotated[str, Header()] = "",
) -> None:
    expected = services.settings.api_key.get_secret_value()
    if not expected:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_KEY is not configured.")
    limiter: RateLimiter = request.app.state.limiter
    client = request.client.host if request.client else ""
    if not limiter.allow(client):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded.")
    if not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key.")


protected = APIRouter(dependencies=[Depends(authorize)])
public = APIRouter()


@public.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)


@public.get("/health")
def health(services: ServicesDep) -> dict[str, str]:
    return {"status": "ok", "chunks_indexed": str(services.chunk_count())}


def _reject_injection(services: Services, question: str) -> None:
    with services.tracer.span("guardrail_input", SpanKind.GUARDRAIL, input=question) as span:
        flagged = services.guard.is_flagged(question)
        span.update(output={"blocked": flagged})
    if flagged:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, BLOCKED_DETAIL)


@protected.post("/query")
def query(body: QueryRequest, services: ServicesDep) -> RAGResponse:
    with services.tracer.span("query", SpanKind.REQUEST, input=body.question):
        _reject_injection(services, body.question)
        return services.pipeline.query(
            body.question, top_k=body.top_k, search_mode=body.search_mode
        )


def _provider_message(error: APIError) -> str:
    logger.warning("Model provider failed: %s: %s", type(error).__name__, error.message)
    return PROVIDER_LIMITED if isinstance(error, RateLimitError) else PROVIDER_ERROR


def _event(name: str, data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@protected.post("/query/stream")
def query_stream(body: QueryRequest, services: ServicesDep) -> StreamingResponse:
    with services.tracer.span("answer_question", SpanKind.REQUEST, input=body.question) as span:
        _reject_injection(services, body.question)
        prepared = services.pipeline.prepare(
            body.question, top_k=body.top_k, search_mode=body.search_mode
        )
        trace_id = span.trace_id

    def events() -> Iterator[str]:
        yield _event(
            "sources",
            [
                {"id": hit.chunk.id, "url": hit.chunk.metadata.get("source", "")}
                for hit in prepared.hits
            ],
        )
        answer: list[str] = []
        try:
            for delta in stream_answer(prepared, services.gateway.stream, trace_id):
                answer.append(delta)
                yield _event("token", delta)
        except BudgetExceededError as error:
            yield _event("error", str(error))
            return
        except APIError as error:
            yield _event("error", _provider_message(error))
            return
        citations, invalid = verify_citations("".join(answer), prepared.hits)
        yield _event(
            "done",
            {
                "citations": [c.chunk_id for c in citations],
                "invalid_citations": invalid,
                "trace_id": trace_id,
            },
        )

    return StreamingResponse(events(), media_type=SSE_MEDIA_TYPE)


@protected.post("/feedback", status_code=status.HTTP_202_ACCEPTED)
def feedback(body: FeedbackRequest, services: ServicesDep) -> None:
    services.tracer.score(body.trace_id, FEEDBACK_SCORE, float(body.helpful), body.comment)


@protected.get("/metrics")
def metrics(services: ServicesDep) -> GatewayMetrics:
    return services.gateway.metrics()


@protected.get("/incidents")
def incidents() -> list[IncidentSummary]:
    return [IncidentSummary(id=i.id, alert=i.alert) for i in INCIDENTS.values()]


def _incident(incident_id: str) -> Incident:
    if incident_id not in INCIDENTS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident.")
    return INCIDENTS[incident_id]


def _agent_tools(services: Services, incident: Incident) -> AbstractContextManager[Any]:
    server = build_server(
        services.environment, incident.id, services.search, services.signer, services.guard
    )
    return open_toolbox(server)


def _investigation(thread_id: str, progress: Progress) -> Investigation:
    return Investigation(
        thread_id=thread_id,
        steps=progress.state["steps"],
        tools_used=progress.state["tools_used"],
        pending_approval=progress.pending,
        report=progress.state["report"],
        stop_reason=progress.state["stop_reason"],
    )


@protected.post("/investigations")
def start_investigation(body: InvestigationRequest, services: ServicesDep) -> Investigation:
    incident = _incident(body.incident_id)
    services.environment.load(incident)
    thread_id = f"{incident.id}{THREAD_SEPARATOR}{uuid4().hex}"
    with (
        services.tracer.span("investigation", SpanKind.AGENT, input=incident.alert) as span,
        _agent_tools(services, incident) as toolbox,
        services.checkpointer() as checkpointer,
    ):
        agent = IncidentAgent(services.gateway, toolbox, services.signer, incident.id)
        progress = start(agent, incident.alert, checkpointer, thread_id)
        span.update(output=progress.state["report"])
    return _investigation(thread_id, progress)


@protected.post("/investigations/{thread_id}/approval")
def decide(thread_id: str, body: ApprovalRequest, services: ServicesDep) -> Investigation:
    incident = _incident(thread_id.partition(THREAD_SEPARATOR)[0])
    with (
        services.tracer.span("approval", SpanKind.AGENT, input=body.approved) as span,
        _agent_tools(services, incident) as toolbox,
        services.checkpointer() as checkpointer,
    ):
        agent = IncidentAgent(services.gateway, toolbox, services.signer, incident.id)
        try:
            progress = resume(agent, body.approved, checkpointer, thread_id)
        except NothingToApproveError as error:
            raise HTTPException(status.HTTP_409_CONFLICT, "Nothing to approve.") from error
        span.update(output=progress.state["report"])
    return _investigation(thread_id, progress)


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is not None:
            app.state.services = services
            app.state.limiter = RateLimiter(services.settings.rate_limit_per_minute)
            yield
            return
        settings = Settings()
        with open_services(settings) as opened:
            app.state.services = opened
            app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
            yield

    app = FastAPI(title="On-call Copilot API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(BudgetExceededError)
    def budget_exceeded(request: Request, error: BudgetExceededError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status.HTTP_429_TOO_MANY_REQUESTS)

    @app.exception_handler(APIError)
    def provider_failed(request: Request, error: APIError) -> JSONResponse:
        return JSONResponse({"detail": _provider_message(error)}, status.HTTP_502_BAD_GATEWAY)

    app.include_router(public)
    app.include_router(protected)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
