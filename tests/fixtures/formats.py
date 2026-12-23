from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from hud import Grade, Setup, Task

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence

    from hud import Trace
    from hud.runtimes import Runtime
    from hud.types import Observation


class Quiz(Task, frozen=True):
    question: str
    expected: str

    @classmethod
    @asynccontextmanager
    async def session(cls, runtime: Runtime, /) -> AsyncGenerator[QuizSession]:
        yield QuizSession()


class QuizSession:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.asked: list[str] = []

    @asynccontextmanager
    async def setup(
        self, task: Quiz, *, observe: Callable[[Observation], None] | None = None
    ) -> AsyncGenerator[Setup]:
        self.asked.append(task.question)
        yield Setup(task.question)

    async def grade(self, task: Quiz, rollouts: Sequence[Trace]) -> list[Grade]:
        return [
            Grade(
                reward=float(rollout.content == task.expected),
                info={"asked": list(self.asked)},
            )
            for rollout in rollouts
        ]
