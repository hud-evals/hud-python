from __future__ import annotations

import hashlib
import json
import re
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Self

from pydantic import ConfigDict, Field, model_validator

from hud.capabilities import Command, MCPCall
from hud.types.task import Solution, Task

from .address import served
from .client import HudClient, connect
from .wire import CONTROL_PORT

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.grade import Grade
    from hud.types.runtime import Provider, Runtime
    from hud.types.task import Setup
    from hud.types.trace import Observation, Trace

    from .env import Environment


class HudTask(Task, frozen=True):
    """A row of a HUD environment: the template ``id`` of environment ``env`` with ``args``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    env: str = Field(min_length=1)
    id: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    slug: str = Field(default="", min_length=1)
    solution: Solution[Annotated[Command | MCPCall, Field(discriminator="protocol")]] | None = None
    verifier: HudTask | None = None
    then: tuple[HudTask, ...] = ()
    nested_sandbox = True
    ports = (CONTROL_PORT,)
    environment: Environment | str | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="The environment itself, or the address where it is already served",
    )

    @property
    def address(self) -> str | None:
        """Where the environment is already served, without credentials."""
        if not isinstance(self.environment, str):
            return None
        return re.sub(r"//.*@", "//", self.environment).partition("?")[0]

    def at(self, address: str) -> Self:
        """This row, its verifier and later tasks against ``address``, or on ``hud``."""
        return self.model_copy(
            update={
                "environment": address,
                "verifier": self.verifier and self.verifier.at(address),
                "then": tuple(task.at(address) for task in self.then),
            }
        )

    @model_validator(mode="before")
    @classmethod
    def _default_slug(cls, row: Any) -> Any:
        match row:
            case {"slug": _}:
                return row
            case {"id": id, "args": args} if args:
                digest = hashlib.sha1(
                    json.dumps(args, sort_keys=True, default=str).encode("utf-8"),
                    usedforsecurity=False,
                ).hexdigest()[:8]
                return {**row, "slug": f"{id}-{digest}"}
            case {"id": id}:
                return {**row, "slug": id}
        return row

    def session(self, place: Provider, run_id: str, /) -> AbstractAsyncContextManager[HudClient]:
        """A session on this row's environment, where it is served or where ``place`` puts it."""
        if isinstance(self.environment, str):
            return self._at(self.environment, run_id)
        return _on(place(self), run_id)

    @asynccontextmanager
    async def _at(self, address: str, run_id: str) -> AsyncGenerator[HudClient]:
        limits = self.runtime_config.limits if self.runtime_config else None
        async with (
            served(address, self.env, self.runtime_config) as dial,
            connect(dial, run_id, limits=limits) as client,
        ):
            yield client

    def setup(
        self, session: HudClient, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set up this row's template; its capabilities are reachable until the block ends."""
        return session.setup(self.id, self.args, observe=observe)

    async def grade(self, session: HudClient, rollouts: Sequence[Trace], /) -> list[Grade]:
        """Grade one rollout, setting the template up first unless ``session`` holds it."""
        if len(rollouts) != 1:
            raise ValueError(f"a HUD task grades one rollout at a time, got {len(rollouts)}")
        return [await session.grade(self.id, self.args, rollouts[0].content)]

    @model_validator(mode="after")
    def _follows_in_its_environment(self) -> Self:
        for task in self.then:
            if task.env != self.env:
                raise ValueError(
                    f"task {task.slug!r} is from environment {task.env!r} and follows "
                    f"{self.slug!r}, which runs in {self.env!r}"
                )
        return self

    @model_validator(mode="after")
    def _foreign_verifier_needs_a_runtime(self) -> Self:
        verifier = self.verifier
        if verifier is not None and verifier.env != self.env and verifier.runtime_config is None:
            raise ValueError(
                f"verifier {verifier.slug!r} is from environment {verifier.env!r}, not "
                f"{self.env!r}: give it a runtime_config so it gets a runtime of its own"
            )
        return self


@asynccontextmanager
async def _on(
    placing: AbstractAsyncContextManager[Runtime], run_id: str
) -> AsyncGenerator[HudClient]:
    async with placing as runtime:
        if runtime.config.networks:
            raise ValueError("a HUD environment does not apply runtime_config.networks")
        dial = partial(runtime.connect, CONTROL_PORT)
        async with connect(dial, run_id, limits=runtime.config.limits) as client:
            yield client
