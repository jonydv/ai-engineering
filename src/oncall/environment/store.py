from __future__ import annotations

from threading import Lock
from typing import Any, LiteralString

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from oncall.environment.models import (
    Deploy,
    Incident,
    LogEntry,
    MetricName,
    MetricPoint,
    Rollback,
)

DEFAULT_SCHEMA = "environment"
READER_ROLE = "oncall_reader"

_SCHEMA_STATEMENTS: tuple[LiteralString, ...] = (
    "CREATE SCHEMA IF NOT EXISTS {schema}",
    """
    CREATE TABLE IF NOT EXISTS {schema}.logs (
        incident_id text NOT NULL, at text NOT NULL, service text NOT NULL,
        level text NOT NULL, message text NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.metrics (
        incident_id text NOT NULL, at text NOT NULL, service text NOT NULL,
        name text NOT NULL, value double precision NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.deploys (
        incident_id text NOT NULL, at text NOT NULL, service text NOT NULL,
        version text NOT NULL, previous_version text NOT NULL, description text NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {schema}.rollbacks (
        incident_id text NOT NULL, service text NOT NULL,
        from_version text NOT NULL, to_version text NOT NULL,
        PRIMARY KEY (incident_id, service, from_version)
    )
    """,
    """
    DO $$ BEGIN
        CREATE ROLE {role} NOLOGIN;
    EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL;
    END $$
    """,
    "GRANT USAGE ON SCHEMA {schema} TO {role}",
    "GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {role}",
)

_DATA_TABLES = ("logs", "metrics", "deploys", "rollbacks")


class UnknownDeployError(LookupError):
    pass


class EnvironmentStore:
    def __init__(self, url: str, schema: str = DEFAULT_SCHEMA) -> None:
        self._names = {"schema": sql.Identifier(schema), "role": sql.Identifier(READER_ROLE)}
        self._lock = Lock()
        self._writer = psycopg.connect(url, autocommit=True, row_factory=dict_row)
        for statement in _SCHEMA_STATEMENTS:
            self._writer.execute(self._query(statement))
        self._reader = psycopg.connect(url, autocommit=True, row_factory=dict_row)
        self._reader.execute(self._query("SET ROLE {role}"))

    def _query(self, statement: LiteralString) -> sql.Composed:
        return sql.SQL(statement).format(**self._names)

    def close(self) -> None:
        self._reader.close()
        self._writer.close()

    def load(self, incident: Incident) -> None:
        with self._lock, self._writer.transaction(), self._writer.cursor() as cursor:
            for table in _DATA_TABLES:
                statement = sql.SQL("DELETE FROM {}.{} WHERE incident_id = %s")
                cursor.execute(
                    statement.format(self._names["schema"], sql.Identifier(table)), (incident.id,)
                )
            cursor.executemany(
                self._query("INSERT INTO {schema}.logs VALUES (%s, %s, %s, %s, %s)"),
                [(incident.id, e.at, e.service, e.level, e.message) for e in incident.logs],
            )
            cursor.executemany(
                self._query("INSERT INTO {schema}.metrics VALUES (%s, %s, %s, %s, %s)"),
                [(incident.id, p.at, p.service, p.name, p.value) for p in incident.metrics],
            )
            cursor.executemany(
                self._query("INSERT INTO {schema}.deploys VALUES (%s, %s, %s, %s, %s, %s)"),
                [
                    (incident.id, d.at, d.service, d.version, d.previous_version, d.description)
                    for d in incident.deploys
                ],
            )

    def _read(self, statement: LiteralString, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._reader.execute(self._query(statement), params).fetchall()

    def read_only_execute(self, statement: LiteralString) -> None:
        self._reader.execute(self._query(statement))

    def logs(
        self, incident_id: str, service: str | None, contains: str | None, limit: int
    ) -> list[LogEntry]:
        rows = self._read(
            """
            SELECT at, service, level, message FROM {schema}.logs
            WHERE incident_id = %(incident)s
              AND (%(service)s::text IS NULL OR service = %(service)s)
              AND (%(contains)s::text IS NULL OR strpos(lower(message), lower(%(contains)s)) > 0)
            ORDER BY at DESC LIMIT %(limit)s
            """,
            {"incident": incident_id, "service": service, "contains": contains, "limit": limit},
        )
        return [LogEntry.model_validate(row) for row in reversed(rows)]

    def metrics(self, incident_id: str, service: str, name: MetricName) -> list[MetricPoint]:
        rows = self._read(
            """
            SELECT at, service, name, value FROM {schema}.metrics
            WHERE incident_id = %(incident)s AND service = %(service)s AND name = %(name)s
            ORDER BY at
            """,
            {"incident": incident_id, "service": service, "name": name},
        )
        return [MetricPoint.model_validate(row) for row in rows]

    def deploys(self, incident_id: str, service: str | None) -> list[Deploy]:
        rows = self._read(
            """
            SELECT at, service, version, previous_version, description FROM {schema}.deploys
            WHERE incident_id = %(incident)s
              AND (%(service)s::text IS NULL OR service = %(service)s)
            ORDER BY at
            """,
            {"incident": incident_id, "service": service},
        )
        return [Deploy.model_validate(row) for row in rows]

    def rollbacks(self, incident_id: str) -> list[Rollback]:
        rows = self._read(
            """
            SELECT incident_id, service, from_version, to_version FROM {schema}.rollbacks
            WHERE incident_id = %(incident)s ORDER BY service
            """,
            {"incident": incident_id},
        )
        return [Rollback.model_validate(row) for row in rows]

    def rollback(self, incident_id: str, service: str, to_version: str) -> Rollback:
        deploy = next(
            (
                d
                for d in reversed(self.deploys(incident_id, service))
                if d.previous_version == to_version
            ),
            None,
        )
        if deploy is None:
            raise UnknownDeployError(f"{service} has no deploy that replaced {to_version}")
        inserted = self._writer.execute(
            self._query(
                "INSERT INTO {schema}.rollbacks VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING"
            ),
            (incident_id, service, deploy.version, to_version),
        )
        return Rollback(
            incident_id=incident_id,
            service=service,
            from_version=deploy.version,
            to_version=to_version,
            already_applied=inserted.rowcount == 0,
        )
