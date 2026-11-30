"""One template per point a task can fail: its start, its grade, or a grade that never comes."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from pydantic import Field

from hud import Environment
from hud.settings import HudSettings

env = Environment("faulty")


class _Fixture(HudSettings):
    # The lifecycle log a test names, if any.
    lifecycle: str | None = Field(default=None, validation_alias="HUD_FIXTURE_LIFECYCLE")


def record(event: str) -> None:
    """Append ``event`` and this process's id to the lifecycle log the test names, if any."""
    log = _Fixture().lifecycle
    if log:
        with Path(log).open("a") as out:
            out.write(f"{event} {os.getpid()}\n")


DAEMONS: list[asyncio.subprocess.Process] = []


@env.initialize
async def record_start() -> None:
    """Log the start, and start a daemon the way an env starts a browser or a display."""
    record("start")
    if _Fixture().lifecycle:
        DAEMONS.append(await asyncio.create_subprocess_exec("sleep", "600"))
        record(f"daemon {DAEMONS[-1].pid}")


@env.shutdown
async def record_stop() -> None:
    for daemon in DAEMONS:
        daemon.kill()
        await daemon.wait()
    record("stop")


@env.template()
async def start_raises():
    raise RuntimeError("start exploded")
    yield "never"


@env.template()
async def grade_raises():
    yield "go"
    raise RuntimeError("grader exploded")
    yield 0.0


@env.template()
async def scoreless():
    yield "go"
    yield {"done": True}
