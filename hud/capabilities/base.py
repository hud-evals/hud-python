from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

LOGGER = logging.getLogger("hud.capabilities")


class _Closable(Protocol):
    async def close(self) -> None: ...


ClientT = TypeVar("ClientT", bound=_Closable)


@asynccontextmanager
async def opened(connect: Callable[[], Awaitable[ClientT]]) -> AsyncGenerator[ClientT]:
    """The client ``connect`` returns, closed on exit without hiding the block's own error."""
    client = await connect()
    try:
        yield client
    except BaseException:
        try:
            await client.close()
        except Exception:
            LOGGER.exception("closing %s failed", type(client).__name__)
        raise
    await client.close()
