"""Byte plumbing between streams: tunnels splice two connections, SSH sessions forward
command output."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncssh


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    # Resets are a normal end for tunneled streams (an SSH client hanging up, a container
    # dying). A reset carries no EOF, so close the far side or it waits forever.
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        writer.close()
        return
    if writer.can_write_eof():
        with contextlib.suppress(OSError):
            writer.write_eof()


async def splice(
    a: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    b: tuple[asyncio.StreamReader, asyncio.StreamWriter],
) -> None:
    """Pipe two byte streams into each other until both directions hit EOF.

    Closes both writers on the way out — under Python 3.12 an unclosed
    connection parks ``Server.wait_closed()`` forever.
    """

    async def _drain_close() -> None:
        for writer in (a[1], b[1]):
            writer.close()
        for writer in (a[1], b[1]):
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    try:
        await asyncio.gather(_pump(a[0], b[1]), _pump(b[0], a[1]))
    except GeneratorExit:
        # Abandoned at loop shutdown: awaiting here would raise "coroutine ignored
        # GeneratorExit", so close synchronously.
        for writer in (a[1], b[1]):
            writer.close()
        raise
    except BaseException:
        await _drain_close()
        raise
    else:
        await _drain_close()


async def forward_output(
    reader: asyncio.StreamReader | asyncssh.SSHReader[bytes],
    writer: asyncssh.SSHWriter[bytes],
) -> None:
    """Forward command output with SSH backpressure."""
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
