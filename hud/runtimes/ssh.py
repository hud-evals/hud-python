from __future__ import annotations

import asyncio
import contextlib
import weakref
from typing import TYPE_CHECKING, cast, final

import asyncssh
from pydantic import AnyUrl

from hud.capabilities import SSH
from hud.types.runtime import Terminal
from hud.utils.futures import settle

from .streams import forward_output

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.types.runtime import Shell


@contextlib.asynccontextmanager
async def serve_ssh(shell: Shell, *, cwd: str | None) -> AsyncGenerator[SSH]:
    """``shell`` over SSH, served from this process until the block ends."""
    host, client = (asyncssh.generate_private_key("ssh-ed25519") for _ in range(2))
    key = client.export_public_key().decode()
    server = _Server(shell)
    acceptor = await asyncssh.listen(
        "127.0.0.1",
        0,
        server_factory=lambda: server,
        process_factory=server.serve,
        server_host_keys=[host],
        authorized_client_keys=asyncssh.import_authorized_keys(key),
        line_editor=False,
        max_startups=None,
        max_sessions=None,
        encoding=None,
    )
    try:
        yield SSH(  # noqa: S604
            name="shell",
            url=AnyUrl(f"ssh://127.0.0.1:{acceptor.get_port()}"),
            host_pubkey=host.export_public_key().decode().strip(),
            client_key=client.export_private_key().decode(),
            shell="sh",
            cwd=cwd,
        )
    finally:
        acceptor.close()
        for connection in list(server.connections):
            connection.close()
            await connection.wait_closed()
        await acceptor.wait_closed()


@final
class _Server(asyncssh.SSHServer):
    def __init__(self, shell: Shell) -> None:
        self._shell = shell
        self.connections: weakref.WeakSet[asyncssh.SSHServerConnection] = weakref.WeakSet()

    def connection_made(self, conn: asyncssh.SSHServerConnection) -> None:
        self.connections.add(conn)

    async def serve(self, session: asyncssh.SSHServerProcess[bytes]) -> None:
        serving = cast("asyncio.Task[None]", asyncio.current_task())

        async def end_with_channel() -> None:
            await session.channel.wait_closed()
            serving.cancel()

        ending = asyncio.create_task(end_with_channel())
        try:
            session.exit(await self._run(session))
        except asyncio.CancelledError:
            session.close()
            raise
        except Exception as exc:  # noqa: BLE001
            session.stderr.write(f"{exc}\n".encode())
            session.exit(255)
        finally:
            ending.cancel()

    async def _run(self, session: asyncssh.SSHServerProcess[bytes]) -> int:
        terminal = None
        if session.term_type is not None:
            columns, rows, *_ = session.term_size
            terminal = Terminal(session.term_type, columns, rows)
        command = session.command or 'exec "$(command -v bash || echo sh)" -l'
        argv = ("sh", "-c", command)
        async with self._shell.start(argv, env={**session.env}, terminal=terminal) as process:

            async def type_in() -> None:
                while True:
                    try:
                        typed = await session.stdin.read(65536)
                    except asyncssh.TerminalSizeChanged:
                        continue
                    except asyncssh.SignalReceived:
                        session.close()
                        return
                    if not typed:
                        process.stdin.write_eof()
                        return
                    process.stdin.write(typed)
                    await process.stdin.drain()

            typing = asyncio.create_task(type_in())
            try:
                async with asyncio.TaskGroup() as printing:
                    printing.create_task(forward_output(process.stdout, session.stdout))
                    printing.create_task(forward_output(process.stderr, session.stderr))
                return await process.wait()
            finally:
                typing.cancel()
                await settle([typing])
