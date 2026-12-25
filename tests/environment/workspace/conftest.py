from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from hud import Environment
from hud.capabilities import SSHClient
from hud.runtimes import LocalRuntime
from tests.fixtures.environments import published_shell, scenario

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
        task.session(runtime, "run") as client,
        task.setup(client) as setup,
        published_shell(setup).open() as ssh,
    ):
        yield workspace, ssh
