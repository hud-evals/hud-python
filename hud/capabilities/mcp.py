"""MCPClient — a fastmcp session whose results come back as ``hud.types`` models."""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any, ClassVar, Self

import fastmcp
import httpx2
import mcp.types as mcp_types
from fastmcp.client.auth import BearerAuth
from fastmcp.client.transports import SSETransport, StreamableHttpTransport

from hud.telemetry.context import TRACE_ID_META_KEY, get_current_trace_id
from hud.types import Tool, ToolResult

from .base import Capability, CapabilityClient

LOGGER = logging.getLogger("hud.capabilities.mcp")


class MCPClient(CapabilityClient):
    """Live MCP session opened over the URL in a ``mcp/2025-11-25`` capability.

    A call made after the transport died opens a new session first. The call in flight
    when it died still raises, since the server may have run it.
    """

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
        self._reconnect_lock = asyncio.Lock()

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

    async def _reconnect_if_dead(self) -> None:
        async with self._reconnect_lock:
            if not self._client.is_connected():
                try:
                    await self._exit_stack.aclose()
                except httpx2.TransportError as exc:
                    # fastmcp re-raises the error that killed the session when it is closed.
                    LOGGER.warning(
                        "MCP session to %s died (%r); reconnecting", self.capability.url, exc
                    )
                await self._exit_stack.enter_async_context(self._client)

    async def list_tools(self) -> list[Tool]:
        """Tools advertised by the MCP server."""
        await self._reconnect_if_dead()
        tools = await self._client.list_tools()
        return [Tool.model_validate(tool.model_dump(mode="json", by_alias=True)) for tool in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a tool and return its result as a HUD ``ToolResult``.

        The result is not validated against the tool's output schema, so content that
        drifts from it still reaches the agent.
        """
        trace_id = get_current_trace_id()
        meta = {TRACE_ID_META_KEY: trace_id} if trace_id is not None else None
        await self._reconnect_if_dead()
        raw = await self._client.session.send_request(
            mcp_types.CallToolRequest(
                params=mcp_types.CallToolRequestParams(name=name, arguments=arguments, _meta=meta),
            ),
            mcp_types.CallToolResult,
        )
        return ToolResult.model_validate(raw.model_dump(mode="json", by_alias=True))

    async def close(self) -> None:
        await self._exit_stack.aclose()
