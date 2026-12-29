from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from oncall.llm.client import ToolDefinition

RETRYABLE_ERRORS = (TimeoutError, ConnectionError)


class ToolResult(BaseModel):
    tool_name: str
    ok: bool
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0


class RegisteredTool:
    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[Any], Any],
        read_only: bool = True,
        requires_approval: bool = False,
        max_retries: int = 1,
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler
        self.read_only = read_only
        self.requires_approval = requires_approval
        self.max_retries = max_retries

    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )

    def invoke(self, raw_args: dict[str, Any], *, approved: bool = False) -> ToolResult:
        t0 = time.perf_counter()
        if self.requires_approval and not approved:
            return ToolResult(
                tool_name=self.name,
                ok=False,
                error=f"Tool '{self.name}' requires human approval before execution.",
            )
        try:
            parsed = self.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                tool_name=self.name,
                ok=False,
                error=f"Invalid arguments: {exc.errors()}",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )

        last_err: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                out = self.handler(parsed)
                return ToolResult(
                    tool_name=self.name,
                    ok=True,
                    output=out,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, RETRYABLE_ERRORS):
                    break
                if attempt < self.max_retries:
                    time.sleep(0.01 * (attempt + 1))

        return ToolResult(
            tool_name=self.name,
            ok=False,
            error=last_err,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def definitions(self) -> list[ToolDefinition]:
        return [t.to_definition() for t in self._tools.values()]

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: set[str] | None = None,
        approved: bool = False,
    ) -> ToolResult:
        if allowed_tools is not None and name not in allowed_tools:
            return ToolResult(tool_name=name, ok=False, error=f"Tool '{name}' denied by policy.")
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(tool_name=name, ok=False, error=f"Unknown tool '{name}'.")
        return tool.invoke(arguments, approved=approved)
