from __future__ import annotations

import asyncio
import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

from hud import Environment

env = Environment("faulty")


class _Fixture(BaseSettings):
    lifecycle: str | None = Field(default=None, validation_alias="HUD_FIXTURE_LIFECYCLE")


def record(event: str) -> None:
    log = _Fixture().lifecycle
    if log:
        with Path(log).open("a") as out:
            out.write(f"{event} {os.getpid()}\n")


DAEMONS: list[asyncio.subprocess.Process] = []


@env.initialize
async def record_start() -> None:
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
