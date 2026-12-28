from __future__ import annotations

from contextlib import AbstractAsyncContextManager, AsyncExitStack
from functools import partial
from typing import Any, Literal, Self

import fastmcp
import mcp.types as mcp_types
from fastmcp.client.auth import BearerAuth
from fastmcp.client.transports import SSETransport, StreamableHttpTransport
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from hud.telemetry.context import TRACE_ID_META_KEY, get_current_trace_id
from hud.types.capability import Action, Capability
from hud.types.content import ToolCall, ToolResult

from .base import opened


class MCP(Capability):
    """An MCP server."""

    protocol: Literal["mcp"] = "mcp"
    transport: Literal["streamable-http", "sse"] = "streamable-http"
    auth_token: str | None = None

    def open(self) -> AbstractAsyncContextManager[MCPClient]:
        """A session with the server, closed on exit."""
        return opened(partial(MCPClient.connect, self))


class MCPCall(Action, ToolCall):
    """A call to one of the server's tools."""

    model_config = ConfigDict(extra="forbid")

    protocol: Literal["mcp"] = "mcp"
    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class Tool(BaseModel):
    name: str
    description: str | None = None
    input_schema: dict[str, JsonValue]


def tool_result(raw: mcp_types.CallToolResult) -> ToolResult:
    """What an MCP server returned, as a HUD ``ToolResult``."""
    return ToolResult.model_validate(
        raw.model_dump(mode="json", include={"content", "structured_content", "is_error"})
    )


class MCPClient:
    """A live session with an ``MCP`` capability."""

    def __init__(
        self,
        capability: MCP,
        client: fastmcp.Client[Any],
        exit_stack: AsyncExitStack,
    ) -> None:
        self.capability = capability
        self._client = client
        self._exit_stack = exit_stack

    @classmethod
    async def connect(cls, cap: MCP) -> Self:
        url = str(cap.url)
        auth = BearerAuth(cap.auth_token) if cap.auth_token else None
        match cap.transport:
            case "sse":
                client: fastmcp.Client[Any] = fastmcp.Client(SSETransport(url, auth=auth))
            case "streamable-http":
                client = fastmcp.Client(StreamableHttpTransport(url, auth=auth))
        stack = AsyncExitStack()
        try:
            await stack.enter_async_context(client)
        except RuntimeError as exc:
            raise ConnectionError(
                f"cannot reach MCP server {cap.name!r} on {cap.url.host}:{cap.url.port} "
                f"from the agent's process: {exc}"
            ) from exc
        return cls(cap, client, stack)

    async def list_tools(self) -> list[Tool]:
        tools = await self._client.list_tools()
        return [Tool.model_validate(tool.model_dump(mode="json")) for tool in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a tool and return its result as a HUD ``ToolResult``."""
        trace_id = get_current_trace_id()
        meta = {TRACE_ID_META_KEY: trace_id} if trace_id is not None else None
        raw = await self._client.session.send_request(
            mcp_types.CallToolRequest(
                params=mcp_types.CallToolRequestParams(name=name, arguments=arguments, _meta=meta),
            ),
            mcp_types.CallToolResult,
        )
        return tool_result(raw)

    async def close(self) -> None:
        await self._exit_stack.aclose()
