from __future__ import annotations

import asyncio
import functools
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from hud.environment.client import connect
from hud.environment.server import bind

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud import Environment
    from hud.environment.client import HudClient
    from hud.types import RuntimeLimits


@asynccontextmanager
async def serving(env: Environment, *, port: int = 0) -> AsyncGenerator[str]:
    await env.start()
    try:
        async with bind(env, port=port) as server:
            host, bound = server.sockets[0].getsockname()[:2]
            yield f"tcp://{host}:{bound}"
    finally:
        await env.stop()


def connected(
    address: str, *, limits: RuntimeLimits | None = None
) -> AbstractAsyncContextManager[HudClient]:
    parts = urlsplit(address)
    dial = functools.partial(asyncio.open_connection, parts.hostname, parts.port)
    return connect(dial, "run", limits=limits)
