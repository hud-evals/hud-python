from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import asyncssh
from daytona import (
    AsyncDaytona,
    AsyncSandbox,
    CreateSandboxFromSnapshotParams,
    CreateSnapshotParams,
    DaytonaNotFoundError,
    Image,
    Resources,
    SessionExecuteRequest,
)
from hud.runtimes.serve import CONTROL_PORT, serve_command
from hud.types import Runtime

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud.types import RuntimeConfig

logger = logging.getLogger(__name__)

SSH_GATEWAY = "ssh.app.daytona.io"
SERVE_SESSION = "hud-serve"
# ``uv run`` puts the project venv on PATH, which the agent's shells inherit, so the task's
# ``pytest`` resolves.
SERVE_COMMAND = f"cd /app && uv run {serve_command('env:env')}"
AUTO_STOP_MINUTES = 10
REFRESH_EVERY_S = 60


@dataclass(frozen=True, kw_only=True)
class DaytonaEndpoint(Runtime):
    sandbox: AsyncSandbox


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
        startup_timeout: float = 120,
    ) -> None:
        self.snapshot = snapshot
        self.image = image
        self.resources = resources
        self.startup_timeout = startup_timeout
        self.snapshot_ready = False
        self.snapshot_lock = asyncio.Lock()

    def __call__(
        self, name: str, config: RuntimeConfig | None, /
    ) -> AbstractAsyncContextManager[DaytonaEndpoint]:
        if config is not None:
            raise ValueError(
                "DaytonaRuntime sizes sandboxes through its snapshot; "
                f"{name!r} is given a runtime_config"
            )
        return self._sandbox()

    @asynccontextmanager
    async def _sandbox(self) -> AsyncGenerator[DaytonaEndpoint]:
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

            await sandbox.process.create_session(SERVE_SESSION)
            command = await sandbox.process.execute_session_command(
                SERVE_SESSION, SessionExecuteRequest(command=SERVE_COMMAND, run_async=True)
            )
            output = asyncio.create_task(
                sandbox.process.get_session_command_logs_async(
                    SERVE_SESSION,
                    command.cmd_id,
                    partial(print, end="", flush=True),
                    partial(print, end="", flush=True, file=sys.stderr),
                )
            )
            teardown.callback(output.cancel)

            access = await sandbox.create_ssh_access(expires_in_minutes=24 * 60)
            ssh = await teardown.enter_async_context(
                asyncssh.connect(SSH_GATEWAY, username=access.token, known_hosts=None)
            )
            listener = await ssh.forward_local_port("127.0.0.1", 0, "127.0.0.1", CONTROL_PORT)
            yield DaytonaEndpoint(f"tcp://127.0.0.1:{listener.get_port()}", sandbox=sandbox)
