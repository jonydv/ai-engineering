from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp.client import Client
from mcp.server import MCPServer
from mcp.types import TextContent

from oncall.llm.client import ToolDefinition
from oncall.mcp_server.constants import APPROVAL_ARGUMENT


class McpToolbox:
    def __init__(self, client: Client, portal: BlockingPortal) -> None:
        self._client = client
        self._portal = portal

    def definitions(self) -> list[ToolDefinition]:
        listed = self._portal.call(self._client.list_tools)
        definitions = []
        for tool in listed.tools:
            schema = dict(tool.input_schema)
            schema["properties"] = {
                name: spec
                for name, spec in schema.get("properties", {}).items()
                if name != APPROVAL_ARGUMENT
            }
            definitions.append(
                ToolDefinition(
                    name=tool.name, description=tool.description or "", parameters=schema
                )
            )
        return definitions

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        result = self._portal.call(self._client.call_tool, name, arguments)
        text = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
        return not result.is_error, text


def _first_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException:
    first = group.exceptions[0]
    return _first_leaf(first) if isinstance(first, BaseExceptionGroup) else first


@contextmanager
def open_toolbox(server: MCPServer) -> Iterator[McpToolbox]:
    try:
        with (
            start_blocking_portal() as portal,
            portal.wrap_async_context_manager(Client(server)) as client,
        ):
            yield McpToolbox(client, portal)
    except BaseExceptionGroup as group:
        leaf = _first_leaf(group)
        raise leaf from leaf.__cause__
