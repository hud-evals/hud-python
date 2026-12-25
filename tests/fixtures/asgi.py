from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal

import uvicorn
from pydantic import AnyUrl
from sse_starlette.sse import AppStatus

from hud.capabilities import MCP
from tests.conftest import eventually

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fastmcp import FastMCP
    from starlette.types import ASGIApp

# sse-starlette ends every event stream in the process once it sees a uvicorn server
# stop, and these servers stop while the process goes on serving others.
AppStatus.disable_automatic_graceful_drain()


@asynccontextmanager
async def serve_asgi(app: ASGIApp) -> AsyncGenerator[int]:
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="error", lifespan="on", ws="websockets-sansio"
        )
    )
    serving = asyncio.create_task(server.serve())
    await eventually(lambda: server.started or serving.done())
    if serving.done():
        serving.result()
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        await serving


@asynccontextmanager
async def mcp_server(
    server: FastMCP,
    *,
    name: str = "tools",
    transport: Literal["streamable-http", "sse"] = "streamable-http",
) -> AsyncGenerator[MCP]:
    path = "/mcp" if transport == "streamable-http" else "/sse"
    async with serve_asgi(server.http_app(path=path, transport=transport)) as port:
        url = AnyUrl(f"http://127.0.0.1:{port}{path}")
        yield MCP(name=name, url=url, transport=transport)
