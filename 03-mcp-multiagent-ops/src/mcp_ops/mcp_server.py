from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mcp_ops.tools import RegisteredTool, ToolRegistry, ToolResult


class ReadLogArgs(BaseModel):
    filename: str = Field(description="Log or runbook filename inside the sandbox directory.")


class QuerySQLArgs(BaseModel):
    sql: str = Field(description="Read-only SELECT query over incident metrics.")


class ServiceStatusArgs(BaseModel):
    service: str = Field(description="Microservice name (e.g., payments-api, auth-gateway).")


class OpsMCPServer:
    """In-process MCP-compatible server exposing sandboxed Files, SQLite DB, and Status API.

    Follows the Model Context Protocol JSON-RPC shape (`initialize`, `tools/list`, `tools/call`)
    so any host application can decouple tools from model providers. Swap the transport for
    `mcp.server.fastmcp` (`--extra mcp`) when running as a standalone stdio/SSE process.
    """

    SERVER_NAME = "enterprise-ops-mcp"
    PROTOCOL_VERSION = "2025-03-26"

    def __init__(self, sandbox_dir: Path | None = None) -> None:
        self.sandbox_dir = sandbox_dir
        self._conn = sqlite3.connect(":memory:")
        self._seed_database()
        self._virtual_files = {
            "payments-api.log": (
                "2026-12-28T10:12:01Z ERROR checkout ERR_PAY_502 upstream timeout (tag=v2.4.1)\n"
                "2026-12-28T10:12:15Z WARN retry queue depth=1840 threshold=500\n"
                "2026-12-28T10:13:00Z ERROR checkout ERR_PAY_502 rate=4.8% (alert: sev1)"
            ),
            "rollback-runbook.md": (
                "When ERR_PAY_502 exceeds 2% for 5 minutes: "
                "`kubectl rollout undo deployment/payments-api -n prod-payments` "
                "and verify p95 latency drops below 450ms."
            ),
        }
        self._service_status = {
            "payments-api": {"state": "degraded", "version": "v2.4.1", "prev_stable": "v2.4.0", "p95_ms": 1240},
            "auth-gateway": {"state": "healthy", "version": "v1.9.3", "prev_stable": "v1.9.2", "p95_ms": 82},
        }
        self.registry = self._build_registry()

    def _seed_database(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "CREATE TABLE service_metrics (ts TEXT, service TEXT, error_rate REAL, p95_ms INTEGER)"
        )
        cur.executemany(
            "INSERT INTO service_metrics VALUES (?, ?, ?, ?)",
            [
                ("10:05", "payments-api", 0.3, 310),
                ("10:10", "payments-api", 1.9, 640),
                ("10:15", "payments-api", 4.8, 1240),
                ("10:15", "auth-gateway", 0.1, 82),
            ],
        )
        self._conn.commit()

    def _read_file(self, args: ReadLogArgs) -> str:
        # Prevent path traversal outside sandbox.
        if ".." in args.filename or "/" in args.filename or "\\" in args.filename:
            raise ValueError("Path traversal blocked by MCP file sandbox.")
        if self.sandbox_dir is not None:
            path = (self.sandbox_dir / args.filename).resolve()
            if path.parent != self.sandbox_dir.resolve():
                raise ValueError("Path outside sandbox root.")
            return path.read_text(encoding="utf-8")
        if args.filename not in self._virtual_files:
            raise FileNotFoundError(f"Unknown sandbox file: {args.filename}")
        return self._virtual_files[args.filename]

    def _query_sql(self, args: QuerySQLArgs) -> list[dict[str, Any]]:
        normalized = args.sql.strip().upper()
        if not normalized.startswith("SELECT"):
            raise PermissionError("Only read-only SELECT queries are allowed on MCP SQL resource.")
        forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "PRAGMA ")
        if any(kw in normalized for kw in forbidden):
            raise PermissionError("Mutating SQL keyword rejected.")
        cur = self._conn.cursor()
        cur.execute(args.sql)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]

    def _get_service_status(self, args: ServiceStatusArgs) -> dict[str, Any]:
        if args.service not in self._service_status:
            raise KeyError(f"Service '{args.service}' not found.")
        return {"service": args.service, **self._service_status[args.service]}

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(
            RegisteredTool(
                name="files.read_log",
                description="Read a sandboxed log or runbook file.",
                args_model=ReadLogArgs,
                handler=self._read_file,  # type: ignore[arg-type]
                read_only=True,
            )
        )
        reg.register(
            RegisteredTool(
                name="db.query_metrics",
                description="Run a read-only SELECT query on service_metrics.",
                args_model=QuerySQLArgs,
                handler=self._query_sql,  # type: ignore[arg-type]
                read_only=True,
            )
        )
        reg.register(
            RegisteredTool(
                name="api.service_status",
                description="Fetch live deployment version and latency for a microservice.",
                args_model=ServiceStatusArgs,
                handler=self._get_service_status,  # type: ignore[arg-type]
                read_only=True,
            )
        )
        return reg

    def handle_rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Minimal JSON-RPC handler mirroring MCP's lifecycle and tool protocol."""
        params = params or {}
        if method == "initialize":
            return {
                "protocolVersion": self.PROTOCOL_VERSION,
                "serverInfo": {"name": self.SERVER_NAME, "version": "0.1.0"},
                "capabilities": {"tools": {}},
            }
        if method == "tools/list":
            return {"tools": [t.model_dump() for t in self.registry.definitions()]}
        if method == "tools/call":
            res = self.registry.call(params.get("name", ""), params.get("arguments", {}))
            return {"result": res.model_dump()}
        raise ValueError(f"Unsupported MCP method: {method}")


class OpsMCPClient:
    """Thin MCP host-side client that discovers and invokes tools exposed by an OpsMCPServer."""

    def __init__(self, server: OpsMCPServer) -> None:
        self.server = server
        self.server_info: dict[str, Any] = {}
        self.tools: list[dict[str, Any]] = []

    def connect(self) -> dict[str, Any]:
        init = self.server.handle_rpc("initialize")
        self.server_info = init["serverInfo"]
        self.tools = self.server.handle_rpc("tools/list")["tools"]
        return init

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        raw = self.server.handle_rpc("tools/call", {"name": name, "arguments": arguments})
        return ToolResult.model_validate(raw["result"])
