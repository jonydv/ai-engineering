from __future__ import annotations

from datetime import UTC, date, datetime
from typing import LiteralString, Protocol

import psycopg
from pydantic import BaseModel


class Usage(BaseModel):
    requests: int = 0
    tokens: int = 0
    cost_usd: float = 0.0


class UsageLedger(Protocol):
    def today(self) -> Usage: ...

    def add(self, tokens: int, cost_usd: float) -> None: ...


def _current_day() -> date:
    return datetime.now(UTC).date()


class InMemoryLedger:
    def __init__(self) -> None:
        self._days: dict[date, Usage] = {}

    def today(self) -> Usage:
        return self._days.get(_current_day(), Usage())

    def add(self, tokens: int, cost_usd: float) -> None:
        used = self.today()
        self._days[_current_day()] = Usage(
            requests=used.requests + 1,
            tokens=used.tokens + tokens,
            cost_usd=used.cost_usd + cost_usd,
        )


_CREATE_TABLE: LiteralString = """
    CREATE TABLE IF NOT EXISTS gateway_usage (
        day date PRIMARY KEY, requests integer NOT NULL,
        tokens bigint NOT NULL, cost_usd double precision NOT NULL
    )
"""
_SELECT_DAY: LiteralString = "SELECT requests, tokens, cost_usd FROM gateway_usage WHERE day = %s"
_ADD_USAGE: LiteralString = """
    INSERT INTO gateway_usage VALUES (%s, 1, %s, %s)
    ON CONFLICT (day) DO UPDATE SET
        requests = gateway_usage.requests + 1,
        tokens = gateway_usage.tokens + EXCLUDED.tokens,
        cost_usd = gateway_usage.cost_usd + EXCLUDED.cost_usd
"""


class PostgresLedger:
    def __init__(self, url: str) -> None:
        self._connection = psycopg.connect(url, autocommit=True)
        self._connection.execute(_CREATE_TABLE)

    def today(self) -> Usage:
        row = self._connection.execute(_SELECT_DAY, (_current_day(),)).fetchone()
        return Usage(requests=row[0], tokens=row[1], cost_usd=row[2]) if row else Usage()

    def add(self, tokens: int, cost_usd: float) -> None:
        self._connection.execute(_ADD_USAGE, (_current_day(), tokens, cost_usd))

    def close(self) -> None:
        self._connection.close()
