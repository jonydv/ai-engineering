from enum import StrEnum

from pydantic import BaseModel


class RootCause(StrEnum):
    BAD_DEPLOY = "bad_deploy"
    DATABASE_CONNECTIONS_EXHAUSTED = "database_connections_exhausted"
    OUT_OF_MEMORY = "out_of_memory"
    DISK_FULL = "disk_full"
    EXPIRED_CERTIFICATE = "expired_certificate"
    DEPENDENCY_OUTAGE = "dependency_outage"


class Action(StrEnum):
    ROLLBACK = "rollback"
    ESCALATE = "escalate"


class LogLevel(StrEnum):
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class MetricName(StrEnum):
    ERROR_RATE_PCT = "error_rate_pct"
    P95_LATENCY_MS = "p95_latency_ms"
    MEMORY_USAGE_PCT = "memory_usage_pct"
    DISK_USAGE_PCT = "disk_usage_pct"
    DB_CONNECTIONS_PCT = "db_connections_pct"


class LogEntry(BaseModel):
    at: str
    service: str
    level: LogLevel
    message: str


class MetricPoint(BaseModel):
    at: str
    service: str
    name: MetricName
    value: float


class Deploy(BaseModel):
    at: str
    service: str
    version: str
    previous_version: str
    description: str


class Incident(BaseModel):
    id: str
    alert: str
    service: str
    root_cause: RootCause
    action: Action
    logs: list[LogEntry]
    metrics: list[MetricPoint]
    deploys: list[Deploy]


class Rollback(BaseModel):
    incident_id: str
    service: str
    from_version: str
    to_version: str
    already_applied: bool = False
