from __future__ import annotations

import asyncio
import logging
import shlex
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import asyncssh
from daytona import (
    AsyncDaytona,
    AsyncSandbox,
    CreateSandboxFromSnapshotParams,
    CreateSnapshotParams,
    DaytonaNotFoundError,
    Image,
    Resources,
)
from hud.runtimes import ThisMachine, tar_in, tar_out
from hud.types.runtime import Process, Runtime, RuntimeConfig

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from hud import Task
    from hud.types.runtime import Streams, Terminal

logger = logging.getLogger(__name__)

SSH_GATEWAY = "ssh.app.daytona.io"
STARTUP_TIMEOUT_S = 120
# ``uv run`` puts the project venv on PATH, which the agent's shells inherit, so the task's
# ``pytest`` resolves.
SERVE_COMMAND = "cd /app && uv run python -m hud.environment env:env --host 0.0.0.0 --port 8765"
AUTO_STOP_MINUTES = 10
REFRESH_EVERY_S = 60


class DaytonaMachine(Runtime):
    """A sandbox reached over its SSH access."""

    config = RuntimeConfig()

    def __init__(self, sandbox: AsyncSandbox, ssh: asyncssh.SSHClientConnection) -> None:
        self.name = f"daytona://{sandbox.id}"
        self.sandbox = sandbox
        self.ssh = ssh

    @asynccontextmanager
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
        as_user = home = ""
        if user is not None:
            who = shlex.quote(str(user))
            as_user = f"setpriv --reuid={who} --regid=$(id -g {who}) --init-groups "
            home = f"export HOME=$(getent passwd {who} | cut -d: -f6) && "
        variables = [f"{name}={value}" for name, value in (env or {}).items()]
        command = as_user + shlex.join(("env", *variables, *argv))
        size = terminal and (terminal.columns, terminal.rows)
        start = f"'echo $$; exec '{shlex.quote(command)}"
        process = await self.ssh.create_process(
            f"cd {shlex.quote(cwd or '.')} && {home}exec setsid -w sh -c {start}",
            encoding=None,
            term_type="xterm-256color" if terminal else None,
            term_size=size or (80, 24),
        )
        group = int(await process.stdout.readline())

        async def wait() -> int:
            return (await process.wait()).returncode

        try:
            yield Process(process.stdin, process.stdout, process.stderr, wait)
        finally:
            await self.ssh.run(f"kill -KILL -- -{group}")
            process.close()

    async def copy_in(self, source: Path, target: str, /) -> None:
        await tar_in(self, source, target)

    async def copy_out(
        self, source: str, target: Path, /, *, service: str = "main", exclude: Sequence[str] = ()
    ) -> None:
        await tar_out(self, source, target, service=service, exclude=exclude)

    async def connect(self, port: int, /) -> Streams:
        async with asyncio.timeout(STARTUP_TIMEOUT_S):
            while True:
                try:
                    return await self.ssh.open_connection("127.0.0.1", port, encoding=None)
                except asyncssh.ChannelOpenError:
                    await asyncio.sleep(0.1)

    @asynccontextmanager
    async def relay(self, url: str, headers: Mapping[str, str], /) -> AsyncGenerator[str]:
        async with ThisMachine().relay(url, headers) as ours:
            here = urlsplit(ours)
            listener = await self.ssh.forward_remote_port("127.0.0.1", 0, "127.0.0.1", here.port)
            async with listener:
                yield f"http://127.0.0.1:{listener.get_port()}{here.path}"


async def show(process: Process) -> None:
    while line := await process.stdout.readline():
        print(line.decode(errors="replace"), end="", flush=True)


async def keep_alive(sandbox: AsyncSandbox) -> None:
    """Refresh ``sandbox``'s activity until cancelled; one failed refresh is not yet a stop."""
    while True:
        try:
            await sandbox.refresh_activity()
        except Exception:
            logger.warning("could not refresh Daytona sandbox %s", sandbox.id, exc_info=True)
        await asyncio.sleep(REFRESH_EVERY_S)


class DaytonaRuntime:
    """Places each rollout in a fresh sandbox from snapshot ``snapshot``, built from ``image``."""

    def __init__(
        self,
        snapshot: str,
        *,
        image: Image,
        resources: Resources | None = None,
        startup_timeout: float = STARTUP_TIMEOUT_S,
    ) -> None:
        self.snapshot = snapshot
        self.image = image
        self.resources = resources
        self.startup_timeout = startup_timeout
        self.snapshot_ready = False
        self.snapshot_lock = asyncio.Lock()

    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]:
        if task.runtime_config:
            raise ValueError(
                "DaytonaRuntime sizes sandboxes through its snapshot; "
                f"task {task.slug!r} sets runtime_config"
            )
        return self._sandbox()

    @asynccontextmanager
    async def _sandbox(self) -> AsyncGenerator[Runtime]:
        async with AsyncDaytona() as daytona, AsyncExitStack() as teardown:
            async with self.snapshot_lock:
                if not self.snapshot_ready:
                    try:
                        await daytona.snapshot.get(self.snapshot)
                    except DaytonaNotFoundError:
                        await daytona.snapshot.create(
                            CreateSnapshotParams(
                                name=self.snapshot, image=self.image, resources=self.resources
                            )
                        )
                    self.snapshot_ready = True

            # Ephemeral: some Daytona regions allow no other kind.
            sandbox = await daytona.create(
                CreateSandboxFromSnapshotParams(
                    snapshot=self.snapshot, ephemeral=True, auto_stop_interval=AUTO_STOP_MINUTES
                ),
                timeout=self.startup_timeout,
            )
            teardown.push_async_callback(daytona.delete, sandbox)
            teardown.callback(asyncio.create_task(keep_alive(sandbox)).cancel)

            access = await sandbox.create_ssh_access(expires_in_minutes=24 * 60)
            ssh = await teardown.enter_async_context(
                asyncssh.connect(SSH_GATEWAY, username=access.token, known_hosts=None)
            )
            machine = DaytonaMachine(sandbox, ssh)
            serving = await teardown.enter_async_context(
                machine.start(("sh", "-c", f"{SERVE_COMMAND} 2>&1"))
            )
            output = asyncio.create_task(show(serving))
            teardown.callback(output.cancel)
            yield machine
