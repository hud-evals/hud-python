from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from hud import Grade, Setup, Task

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence

    from hud import Trace
    from hud.types import Observation, Provider


class Quiz(Task, frozen=True):
    question: str
    expected: str

    @asynccontextmanager
    async def session(self, place: Provider, run_id: str, /) -> AsyncGenerator[list[str]]:
        yield []

    @asynccontextmanager
    async def setup(
        self, session: list[str], /, *, observe: Callable[[Observation], None] | None = None
    ) -> AsyncGenerator[Setup]:
        session.append(self.question)
        yield Setup(self.question).model_copy(update={"arguments": {"question": self.question}})

    async def grade(self, session: list[str], rollouts: Sequence[Trace], /) -> list[Grade]:
        return [
            Grade(reward=float(rollout.content == self.expected), info={"asked": list(session)})
            for rollout in rollouts
        ]
