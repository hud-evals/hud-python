from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud import Environment, HudTask

if TYPE_CHECKING:
    from pathlib import Path

    from hud.capabilities import Capability


def checked() -> Environment:
    env = Environment("checked")

    @env.template()
    async def check(n: int = 0):
        answer = yield "say yes"
        yield 1.0 if answer == "yes" else 0.0

    return env


def scenario(env: Environment) -> HudTask:

    @env.template(id="scenario")
    async def run():
        yield "scenario"
        yield 1.0

    return run()


def workspace_task(root: Path, *, capabilities: tuple[Capability, ...] = (), **workspace: Any):
    env = Environment("ws", capabilities=capabilities)
    env.workspace(root, guest_path=str(root), **workspace)

    @env.template()
    async def task(prompt: str = "Do the task."):
        yield prompt
        yield 1.0

    return task
