from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

from hud.types.runtime import Process

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable


@contextlib.asynccontextmanager
async def grouped(
    process: Process, name: str, kill: Callable[[str], Awaitable[None]]
) -> AsyncGenerator[Process]:
    """A command that first prints its process group, which ``kill`` ends with the block."""
    group = (await process.stdout.readline()).decode(errors="replace").strip()
    if not group.isdigit():
        problem = group or (await process.stderr.read()).decode(errors="replace").strip()
        raise RuntimeError(f"{name}: cannot run a command: {problem}")
    exited = asyncio.ensure_future(process.wait())
    try:
        yield Process(process.stdin, process.stdout, process.stderr, lambda: asyncio.shield(exited))
    finally:
        if not exited.done():
            quiet = "2>/dev/null"
            await kill(f"kill -9 -{group} {quiet} || kill -9 {group} {quiet} || ! kill -0 {group}")
            await exited
