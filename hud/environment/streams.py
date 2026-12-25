from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncssh


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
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
    """Pipe two byte streams into each other until both reach EOF, then close both writers."""

    def close_both() -> None:
        for writer in (a[1], b[1]):
            writer.close()

    async def close_both_and_wait() -> None:
        close_both()
        for writer in (a[1], b[1]):
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    try:
        await asyncio.gather(_pump(a[0], b[1]), _pump(b[0], a[1]))
    except GeneratorExit:
        close_both()
        raise
    except BaseException:
        await close_both_and_wait()
        raise
    else:
        await close_both_and_wait()


async def forward_output(
    reader: asyncio.StreamReader | asyncssh.SSHReader[bytes],
    writer: asyncssh.SSHWriter[bytes],
) -> None:
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
