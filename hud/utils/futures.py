from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable
    from contextlib import AbstractAsyncContextManager

LOGGER = logging.getLogger("hud.utils.futures")


@asynccontextmanager
async def uninterrupted[T](context: AbstractAsyncContextManager[T]) -> AsyncGenerator[T]:
    """``context``, whose exit finishes even when a cancellation lands during it."""
    stack = AsyncExitStack()
    try:
        yield await stack.enter_async_context(context)
    finally:
        closing = asyncio.create_task(stack.__aexit__(*sys.exc_info()))
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await settle([closing])
            raise


async def settle(tasks: Iterable[asyncio.Future[Any]]) -> None:
    """Wait for ``tasks`` to finish, logging each failure other than a cancellation."""
    pending = list(tasks)
    if not pending:
        return
    await asyncio.wait(pending)
    for task in pending:
        report_failure(task)


def report_failure(task: asyncio.Future[Any]) -> None:
    """Log what a finished ``task`` raised, unless it was cancelled; fits a done callback."""
    if not task.cancelled() and (failure := task.exception()) is not None:
        LOGGER.error("task %r failed", task, exc_info=failure)
