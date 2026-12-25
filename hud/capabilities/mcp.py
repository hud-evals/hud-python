"""MCPClient — a fastmcp session whose results come back as ``hud.types`` models."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any, ClassVar, Self

import fastmcp
import mcp.types as mcp_types
from fastmcp.client.auth import BearerAuth
from fastmcp.client.transports import SSETransport, StreamableHttpTransport

from hud.telemetry.context import TRACE_ID_META_KEY, get_current_trace_id
from hud.types import Tool, ToolResult

from .base import Capability, CapabilityClient


class MCPClient(CapabilityClient):
    """Live MCP session opened over the URL in a ``mcp/2025-11-25`` capability."""

    protocol: ClassVar[str] = "mcp/2025-11-25"

    def __init__(
        self,
        capability: Capability,
        client: fastmcp.Client[Any],
        exit_stack: AsyncExitStack,
    ) -> None:
        self.capability = capability
        self._client = client
        self._exit_stack = exit_stack

    @classmethod
    async def connect(cls, cap: Capability) -> Self:
        token = cap.params.get("auth_token")
        auth = BearerAuth(token) if token else None
        transport = cap.params.get("transport")
        if transport == "sse":
            client: fastmcp.Client[Any] = fastmcp.Client(SSETransport(cap.url, auth=auth))
        elif transport == "streamable-http":
            client = fastmcp.Client(StreamableHttpTransport(cap.url, auth=auth))
        else:
            client = fastmcp.Client(cap.url, auth=auth)
        stack = AsyncExitStack()
        await stack.enter_async_context(client)
        return cls(cap, client, stack)

    async def list_tools(self) -> list[Tool]:
        """Tools advertised by the MCP server."""
        tools = await self._client.list_tools()
        return [Tool.model_validate(tool.model_dump(mode="json", by_alias=True)) for tool in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a tool and return its result as a HUD ``ToolResult``.

        The result is not validated against the tool's output schema, so content that
        drifts from it still reaches the agent.
        """
        trace_id = get_current_trace_id()
        meta = {TRACE_ID_META_KEY: trace_id} if trace_id is not None else None
        raw = await self._client.session.send_request(
            mcp_types.CallToolRequest(
                params=mcp_types.CallToolRequestParams(name=name, arguments=arguments, _meta=meta),
            ),
            mcp_types.CallToolResult,
        )
        result = raw.model_dump(mode="json", by_alias=True)
        result["content"] = [_video_block(block) for block in result["content"]]
        return ToolResult.model_validate(result)

    async def close(self) -> None:
        await self._exit_stack.aclose()


def _video_block(block: dict[str, Any]) -> dict[str, Any]:
    """MCP has no video block, so a server sends a video as an embedded blob resource."""
    resource = block.get("resource") or {}
    mime_type = resource.get("mimeType") or ""
    if block["type"] != "resource" or "blob" not in resource or not mime_type.startswith("video/"):
        return block
    return {
        "type": "video",
        "data": resource["blob"],
        "mimeType": mime_type,
        "_meta": block.get("_meta"),
    }
