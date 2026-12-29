from __future__ import annotations

from collections.abc import Callable
from typing import Final, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from oncall.core.schemas import ScoredChunk
from oncall.environment.models import Deploy, LogEntry, MetricName, MetricPoint, Rollback
from oncall.environment.store import EnvironmentStore, UnknownDeployError
from oncall.gateway.constants import QUARANTINE_NOTICE
from oncall.gateway.guardrails import InjectionGuard
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.constants import (
    DEFAULT_LOG_ENTRIES,
    MAX_LOG_ENTRIES,
    RUNBOOK_RESULTS,
    SERVER_NAME,
    TOOL_DESCRIPTIONS,
    ToolName,
)

RunbookSearch = Callable[[str, int], list[ScoredChunk]]
LOG_LEVEL: Final[Literal["WARNING"]] = "WARNING"


class Snippet(BaseModel):
    id: str
    title: str
    text: str


class RunbookResults(BaseModel):
    snippets: list[Snippet]


class LogResults(BaseModel):
    entries: list[LogEntry]


class MetricResults(BaseModel):
    points: list[MetricPoint]


class DeployResults(BaseModel):
    deploys: list[Deploy]
    rollbacks: list[Rollback]


def build_server(
    environment: EnvironmentStore,
    incident_id: str,
    search: RunbookSearch,
    signer: ApprovalSigner,
    guard: InjectionGuard | None = None,
) -> MCPServer:
    server = MCPServer(SERVER_NAME, log_level=LOG_LEVEL)

    def screen(texts: list[str]) -> list[str]:
        if guard is None or not texts:
            return texts
        return [
            QUARANTINE_NOTICE if bad else text
            for text, bad in zip(texts, guard.flags(texts), strict=True)
        ]

    @server.tool(description=TOOL_DESCRIPTIONS[ToolName.SEARCH_RUNBOOKS])
    def search_runbooks(query: str) -> RunbookResults:
        hits = search(query, RUNBOOK_RESULTS)
        texts = screen([hit.chunk.text for hit in hits])
        return RunbookResults(
            snippets=[
                Snippet(id=hit.chunk.id, title=str(hit.chunk.metadata.get("title", "")), text=text)
                for hit, text in zip(hits, texts, strict=True)
            ]
        )

    @server.tool(description=TOOL_DESCRIPTIONS[ToolName.QUERY_LOGS])
    def query_logs(
        service: str | None = None,
        contains: str | None = None,
        limit: int = DEFAULT_LOG_ENTRIES,
    ) -> LogResults:
        bounded = max(1, min(limit, MAX_LOG_ENTRIES))
        entries = environment.logs(incident_id, service, contains, bounded)
        messages = screen([entry.message for entry in entries])
        return LogResults(
            entries=[
                entry.model_copy(update={"message": message})
                for entry, message in zip(entries, messages, strict=True)
            ]
        )

    @server.tool(description=TOOL_DESCRIPTIONS[ToolName.QUERY_METRICS])
    def query_metrics(service: str, metric: MetricName) -> MetricResults:
        return MetricResults(points=environment.metrics(incident_id, service, metric))

    @server.tool(description=TOOL_DESCRIPTIONS[ToolName.LIST_DEPLOYS])
    def list_deploys(service: str | None = None) -> DeployResults:
        return DeployResults(
            deploys=environment.deploys(incident_id, service),
            rollbacks=environment.rollbacks(incident_id),
        )

    @server.tool(description=TOOL_DESCRIPTIONS[ToolName.ROLLBACK])
    def rollback(service: str, to_version: str, approval_token: str = "") -> Rollback:
        if not signer.verify(approval_token, incident_id, service, to_version):
            raise ToolError("Rollback needs a valid approval token from a human.")
        try:
            return environment.rollback(incident_id, service, to_version)
        except UnknownDeployError as error:
            raise ToolError(str(error)) from error

    return server
