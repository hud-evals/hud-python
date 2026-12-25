from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from hud.environment.server import bind
from hud.types import Runtime

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud import Environment


@asynccontextmanager
async def serving(env: Environment, *, port: int = 0) -> AsyncGenerator[Runtime]:
    await env.start()
    try:
        async with bind(env, port=port) as server:
            host, bound = server.sockets[0].getsockname()[:2]
            yield Runtime(f"tcp://{host}:{bound}")
    finally:
        await env.stop()
