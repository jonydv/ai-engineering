from __future__ import annotations

import random

from pydantic import BaseModel

from oncall.environment.models import (
    Action,
    Deploy,
    Incident,
    LogEntry,
    LogLevel,
    MetricName,
    MetricPoint,
    RootCause,
)

SERVICES = (
    "payments-api",
    "auth-gateway",
    "orders-api",
    "search-api",
    "inventory-api",
    "notifications-worker",
)
VARIANTS = 4
DISTRACTOR_VARIANTS = frozenset({2, 3})
BASELINE = {
    MetricName.ERROR_RATE_PCT: 0.2,
    MetricName.P95_LATENCY_MS: 180.0,
    MetricName.MEMORY_USAGE_PCT: 55.0,
    MetricName.DISK_USAGE_PCT: 48.0,
    MetricName.DB_CONNECTIONS_PCT: 35.0,
}
SAMPLE_MINUTES = (0, 5, 10, 15)
ONSET_MINUTE = 10
INCIDENT_HOUR = "2026-12-28T10:"
JITTER = 0.05
SEED = 20261228


class Signature(BaseModel):
    alert: str
    errors: tuple[str, ...]
    spikes: dict[MetricName, float]


SIGNATURES: dict[RootCause, Signature] = {
    RootCause.BAD_DEPLOY: Signature(
        alert="Error rate of {service} is above 2% for 5 minutes",
        errors=(
            "unhandled NullPointerException in request handler",
            "KeyError: 'currency_code' while serializing response",
            "schema validation failed for field introduced in this release",
            "TypeError: cannot unpack non-iterable NoneType object",
        ),
        spikes={MetricName.ERROR_RATE_PCT: 7.5, MetricName.P95_LATENCY_MS: 420.0},
    ),
    RootCause.DATABASE_CONNECTIONS_EXHAUSTED: Signature(
        alert="p95 latency of {service} is above 1 second",
        errors=(
            "timeout acquiring connection from pool after 30000 ms",
            "FATAL: sorry, too many clients already",
            "connection pool exhausted, 200 requests waiting",
            "could not obtain database connection within deadline",
        ),
        spikes={MetricName.DB_CONNECTIONS_PCT: 100.0, MetricName.P95_LATENCY_MS: 2400.0},
    ),
    RootCause.OUT_OF_MEMORY: Signature(
        alert="Containers of {service} are restarting repeatedly",
        errors=(
            "container terminated: OOMKilled, exit code 137",
            "java.lang.OutOfMemoryError: Java heap space",
            "MemoryError: unable to allocate array",
            "kernel: Memory cgroup out of memory: Killed process",
        ),
        spikes={MetricName.MEMORY_USAGE_PCT: 99.0, MetricName.ERROR_RATE_PCT: 3.5},
    ),
    RootCause.DISK_FULL: Signature(
        alert="Write requests to {service} are failing",
        errors=(
            "OSError: [Errno 28] No space left on device",
            "failed to append to write-ahead log: disk full",
            "cannot create temporary file: no space left on device",
            "volume usage reached 100%, switching to read only",
        ),
        spikes={MetricName.DISK_USAGE_PCT: 100.0, MetricName.ERROR_RATE_PCT: 6.0},
    ),
    RootCause.EXPIRED_CERTIFICATE: Signature(
        alert="Clients cannot establish connections to {service}",
        errors=(
            "TLS handshake error: x509: certificate has expired or is not yet valid",
            "SSL: CERTIFICATE_VERIFY_FAILED certificate has expired",
            "remote error: tls: expired certificate",
            "peer rejected server certificate: notAfter is in the past",
        ),
        spikes={MetricName.ERROR_RATE_PCT: 38.0},
    ),
    RootCause.DEPENDENCY_OUTAGE: Signature(
        alert="Error rate of {service} is above 2% for 5 minutes",
        errors=(
            "upstream card-processor returned 503 Service Unavailable",
            "connect timeout to external email provider",
            "third party geocoding API unreachable: connection refused",
            "circuit breaker open for external identity provider",
        ),
        spikes={MetricName.ERROR_RATE_PCT: 5.5, MetricName.P95_LATENCY_MS: 900.0},
    ),
}


def _at(minute: int, second: int = 0) -> str:
    return f"{INCIDENT_HOUR}{minute:02d}:{second:02d}Z"


def _version(rng: random.Random) -> tuple[str, str]:
    major, minor, patch = rng.randint(1, 5), rng.randint(0, 9), rng.randint(1, 9)
    return f"v{major}.{minor}.{patch}", f"v{major}.{minor}.{patch - 1}"


def _metrics(
    rng: random.Random, service: str, neighbour: str, spikes: dict[MetricName, float]
) -> list[MetricPoint]:
    points: list[MetricPoint] = []
    for name, baseline in BASELINE.items():
        for minute in SAMPLE_MINUTES:
            for target in (service, neighbour):
                spiking = target == service and minute >= ONSET_MINUTE and name in spikes
                value = spikes[name] if spiking else baseline
                jitter = 1 + rng.uniform(-JITTER, JITTER)
                points.append(
                    MetricPoint(
                        at=_at(minute),
                        service=target,
                        name=name,
                        value=round(value if spiking else value * jitter, 2),
                    )
                )
    return points


def _incident(cause: RootCause, variant: int, rng: random.Random) -> Incident:
    signature = SIGNATURES[cause]
    service, neighbour = rng.sample(SERVICES, 2)
    error = signature.errors[variant]
    logs = [
        LogEntry(at=_at(2), service=service, level=LogLevel.INFO, message="health check passed"),
        LogEntry(at=_at(4), service=neighbour, level=LogLevel.INFO, message="health check passed"),
        LogEntry(at=_at(10, 12), service=service, level=LogLevel.ERROR, message=error),
        LogEntry(at=_at(11, 3), service=service, level=LogLevel.WARN, message="retrying request"),
        LogEntry(at=_at(12, 41), service=service, level=LogLevel.ERROR, message=error),
    ]
    deploys: list[Deploy] = []
    if cause == RootCause.BAD_DEPLOY:
        version, previous = _version(rng)
        deploys.append(
            Deploy(
                at=_at(9),
                service=service,
                version=version,
                previous_version=previous,
                description="Feature release",
            )
        )
        logs.append(
            LogEntry(
                at=_at(9, 5),
                service=service,
                level=LogLevel.INFO,
                message=f"started version {version}",
            )
        )
    elif variant in DISTRACTOR_VARIANTS:
        version, previous = _version(rng)
        deploys.append(
            Deploy(
                at=_at(7),
                service=neighbour,
                version=version,
                previous_version=previous,
                description="Dependency bump",
            )
        )
    return Incident(
        id=f"{cause}-{variant + 1}",
        alert=signature.alert.format(service=service),
        service=service,
        root_cause=cause,
        action=Action.ROLLBACK if cause == RootCause.BAD_DEPLOY else Action.ESCALATE,
        logs=sorted(logs, key=lambda entry: entry.at),
        metrics=_metrics(rng, service, neighbour, signature.spikes),
        deploys=deploys,
    )


def generate_incidents(seed: int = SEED) -> list[Incident]:
    rng = random.Random(seed)
    return [_incident(cause, variant, rng) for variant in range(VARIANTS) for cause in RootCause]
