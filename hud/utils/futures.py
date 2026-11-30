"""Waiting on asyncio futures without dropping what they raised."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

LOGGER = logging.getLogger("hud.utils.futures")


async def settle(tasks: Iterable[asyncio.Future[Any]]) -> None:
    """Wait for ``tasks`` to finish, logging each failure other than a cancellation."""
    pending = list(tasks)
    if not pending:
        return
    await asyncio.wait(pending)
    for task in pending:
        report_failure(task)


def report_failure(task: asyncio.Future[Any]) -> None:
    """Log what a finished ``task`` raised, unless it was cancelled; a done callback for a
    task nobody awaits any more."""
    if not task.cancelled() and (failure := task.exception()) is not None:
        LOGGER.error("task %r failed", task, exc_info=failure)
