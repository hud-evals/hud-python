from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from hud.environment.client import Served
from hud.environment.server import bind
from hud.runtimes.dial import dialer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud import Environment
    from hud.types import RuntimeLimits


def at(url: str, limits: RuntimeLimits | None = None) -> Served:
    return Served(url, dialer(url), limits)


@asynccontextmanager
async def serving(env: Environment, *, port: int = 0) -> AsyncGenerator[Served]:
    await env.start()
    try:
        async with bind(env, port=port) as server:
            host, bound = server.sockets[0].getsockname()[:2]
            yield at(f"tcp://{host}:{bound}")
    finally:
        await env.stop()
