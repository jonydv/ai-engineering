from enum import StrEnum

SERVER_NAME = "oncall-ops"
APPROVAL_ARGUMENT = "approval_token"
MAX_LOG_ENTRIES = 50
DEFAULT_LOG_ENTRIES = 20
RUNBOOK_RESULTS = 4


class ToolName(StrEnum):
    SEARCH_RUNBOOKS = "search_runbooks"
    QUERY_LOGS = "query_logs"
    QUERY_METRICS = "query_metrics"
    LIST_DEPLOYS = "list_deploys"
    ROLLBACK = "rollback"


class Transport(StrEnum):
    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable-http"


APPROVAL_REQUIRED = frozenset({ToolName.ROLLBACK})

TOOL_DESCRIPTIONS: dict[ToolName, str] = {
    ToolName.SEARCH_RUNBOOKS: "Search operational runbooks and Kubernetes documentation.",
    ToolName.QUERY_LOGS: "Read recent log entries, optionally filtered by service and text.",
    ToolName.QUERY_METRICS: "Read the recent time series of one metric for one service.",
    ToolName.LIST_DEPLOYS: "List recent deployments with their previous versions.",
    ToolName.ROLLBACK: (
        "Roll a service back to the version that a recent deployment replaced. "
        "Changes production and requires human approval."
    ),
}
