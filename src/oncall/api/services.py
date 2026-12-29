from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver

from oncall.core.settings import Settings
from oncall.core.tracing import Tracer, build_tracer
from oncall.environment.store import EnvironmentStore
from oncall.gateway.cache import ResponseCache
from oncall.gateway.classifier import build_guard
from oncall.gateway.gateway import Budget, Gateway
from oncall.gateway.guardrails import InjectionGuard
from oncall.gateway.ledger import PostgresLedger
from oncall.llm.client import get_live_llm
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.server import RunbookSearch
from oncall.retrieval.factory import build_retriever
from oncall.retrieval.pipeline import AnsweringPipeline


@dataclass
class Services:
    settings: Settings
    gateway: Gateway
    pipeline: AnsweringPipeline
    guard: InjectionGuard
    tracer: Tracer
    environment: EnvironmentStore
    signer: ApprovalSigner
    search: RunbookSearch
    checkpointer: Callable[[], AbstractContextManager[BaseCheckpointSaver[str]]]
    chunk_count: Callable[[], int]


@contextmanager
def open_services(settings: Settings) -> Iterator[Services]:
    llm = get_live_llm(settings)
    tracer = build_tracer(settings)
    guard = build_guard(settings)
    retriever = build_retriever(settings)
    ledger = PostgresLedger(settings.database_url)
    environment = EnvironmentStore(settings.database_url)
    gateway = Gateway(
        llm,
        ledger=ledger,
        cache=ResponseCache(ttl_s=settings.cache_ttl_s),
        budget=Budget(
            daily_tokens=settings.daily_token_budget,
            daily_cost_usd=settings.daily_cost_budget_usd,
        ),
        tracer=tracer,
        resolve_model=llm.resolve_model,
    )

    @contextmanager
    def checkpointer() -> Iterator[BaseCheckpointSaver[str]]:
        with PostgresSaver.from_conn_string(settings.database_url) as saver:
            yield saver

    with PostgresSaver.from_conn_string(settings.database_url) as saver:
        saver.setup()
    try:
        yield Services(
            settings=settings,
            gateway=gateway,
            pipeline=AnsweringPipeline(retriever, gateway, guard=guard, tracer=tracer),
            guard=guard,
            tracer=tracer,
            environment=environment,
            signer=ApprovalSigner(settings.approval_secret.get_secret_value()),
            search=lambda query, limit: retriever.search(query, top_k=limit),
            checkpointer=checkpointer,
            chunk_count=retriever.store.chunk_count,
        )
    finally:
        tracer.flush()
        environment.close()
        ledger.close()
        retriever.store.close()
