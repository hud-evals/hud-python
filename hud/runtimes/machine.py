from __future__ import annotations

import asyncio
import contextlib
import os
import struct
import sys
from typing import TYPE_CHECKING, Any, cast, final
from urllib.parse import urlsplit

from hud.types.runtime import (
    Process,
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    Terminal,
)
from hud.utils.futures import settle
from hud.utils.process import ProcessOutput, create_process_group_exec, inherit_environment

from .files import tar_in, tar_out
from .streams import splice

if sys.platform != "win32":
    import fcntl
    import pty
    import termios

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from pathlib import Path

    from hud.types.runtime import Streams


@final
class ThisMachine(Runtime):
    """This machine itself; ``ports`` are the ones served on another port than their own."""

    name = "this machine"
    config = RuntimeConfig()

    def __init__(self, *, ports: Mapping[int, int] | None = None) -> None:
        self._ports = ports or {}

    @contextlib.asynccontextmanager
    async def start(
        self,
        argv: Sequence[str],
        /,
        *,
        service: str = "main",
        user: str | int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AsyncGenerator[Process]:
        if service != "main":
            raise ValueError(f"{self.name} runs no services, so it has no {service!r}")
        own = {
            name: value
            for name, value in inherit_environment().items()
            if name in ("PATH", "HOME") or name.startswith("DOCKER_")
        }
        variables = {**own, **(env or {})}
        options: dict[str, Any] = {"env": variables, "cwd": cwd, "user": user}
        async with contextlib.AsyncExitStack() as opened:
            if terminal is None:
                group = await create_process_group_exec(
                    *argv,
                    term_timeout=0,
                    **options,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdin = cast("asyncio.StreamWriter", group.process.stdin)
                stdout = cast("asyncio.StreamReader", group.process.stdout)
                stderr = cast("asyncio.StreamReader", group.process.stderr)
            else:
                screen, end = pty.openpty()
                output = ProcessOutput(screen)
                opened.callback(output.finish)
                try:
                    size = struct.pack("HHHH", terminal.rows, terminal.columns, 0, 0)
                    fcntl.ioctl(end, termios.TIOCSWINSZ, size)
                    keys, protocol = await asyncio.get_running_loop().connect_write_pipe(
                        asyncio.streams.FlowControlMixin, os.fdopen(os.dup(screen), "wb", 0)
                    )
                    opened.callback(keys.close)
                    group = await create_process_group_exec(
                        *argv, term_timeout=0, **options, stdin=end, stdout=end, stderr=end
                    )
                finally:
                    os.close(end)
                await output.start()
                stdin = asyncio.StreamWriter(keys, protocol, None, asyncio.get_running_loop())
                stdout = output.reader
                stderr = asyncio.StreamReader()
                stderr.feed_eof()
            try:
                yield Process(stdin, stdout, stderr, group.process.wait)
            finally:
                if group.returncode is None:
                    await group.terminate()

    async def copy_in(self, source: Path, target: str, /) -> None:
        await tar_in(self, source, target)

    async def copy_out(
        self, source: str, target: Path, /, *, service: str = "main", exclude: Sequence[str] = ()
    ) -> None:
        await tar_out(self, source, target, service=service, exclude=exclude)

    async def connect(self, port: int, /) -> Streams:
        async with asyncio.timeout(RuntimeLimits().startup_timeout_s):
            while True:
                try:
                    return await asyncio.open_connection("127.0.0.1", self._ports.get(port, port))
                except ConnectionRefusedError:
                    await asyncio.sleep(0.1)

    @contextlib.asynccontextmanager
    async def relay(self, url: str, headers: Mapping[str, str], /) -> AsyncGenerator[str]:
        target = urlsplit(url)
        secure = target.scheme == "https"
        host, port = cast("str", target.hostname), target.port or (443 if secure else 80)
        sent = {**headers, "Host": target.netloc, "Connection": "close"}
        ours = {name.lower() for name in sent}
        carrying: set[asyncio.Task[None]] = set()

        async def carry(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            carrying.add(task := cast("asyncio.Task[None]", asyncio.current_task()))
            task.add_done_callback(carrying.discard)
            request, *lines = (await reader.readuntil(b"\r\n\r\n")).splitlines()[:-1]
            theirs = [line for line in lines if line.split(b":")[0].decode().lower() not in ours]
            added = [f"{name}: {value}".encode() for name, value in sent.items()]
            upstream = await asyncio.open_connection(host, port, ssl=secure or None)
            upstream[1].write(b"\r\n".join((request, *theirs, *added, b"", b"")))
            await splice((reader, writer), upstream)

        server = await asyncio.start_server(carry, "127.0.0.1", 0)
        try:
            yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}{target.path}"
        finally:
            server.close()
            for task in carrying:
                task.cancel()
            await settle([*carrying])
