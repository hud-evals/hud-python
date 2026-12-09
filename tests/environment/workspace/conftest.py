from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from hud import Environment
from hud.capabilities import SSHClient
from hud.environment.client import connect
from hud.runtime import LocalRuntime
from tests.fixtures.environments import scenario

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from hud.environment import Workspace

if sys.platform == "win32":
    collect_ignore_glob = ["test_*.py"]


@asynccontextmanager
async def shell(root: Path, **options: Any) -> AsyncGenerator[tuple[Workspace, SSHClient]]:
    env = Environment("workspace")
    workspace = env.workspace(root, track_files=False, **options)
    task = scenario(env)
    async with (
        LocalRuntime(env)(task) as runtime,
        connect(runtime) as client,
        client.setup(task.id, task.args) as setup,
        SSHClient.open(next(cap for cap in setup.capabilities if cap.name == "shell")) as ssh,
    ):
        yield workspace, ssh
