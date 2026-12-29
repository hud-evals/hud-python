from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Self

from pydantic import ConfigDict, Field, model_validator

from hud.capabilities import Command, MCPCall
from hud.runtimes.dial import dialer
from hud.runtimes.serve import CONTROL_PORT
from hud.types.task import Solution, Task

from .client import HudClient, Served, connect
from .deployed import leased

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.grade import Grade
    from hud.types.runtime import Provider, Runtime
    from hud.types.task import Setup
    from hud.types.trace import Observation, Trace

    from .env import Environment

LOGGER = logging.getLogger("hud.environment.task")


class HudTask(Task, frozen=True):
    """A row of a HUD environment: the template ``id`` of environment ``env`` with ``args``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    env: str = Field(min_length=1)
    id: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    slug: str = Field(default="", min_length=1)
    solution: Solution[Annotated[Command | MCPCall, Field(discriminator="protocol")]] | None = None
    verifier: HudTask | None = None
    environment: Environment | None = Field(default=None, exclude=True, repr=False)
    _address: str | None = None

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

    def at(self, address: str) -> Self:
        """This row on a served environment: ``tcp://host:port``, ``tls://host``, or ``hud``."""
        if re.fullmatch(r"hud|tcp://[^/?#@]+:\d+|tls://[^/?#@]+", address) is None:
            raise ValueError(
                "an address is tcp://host:port or tls://host, with no user, path or query, or hud"
            )
        row = self.model_copy()
        row._address = address  # noqa: SLF001
        return row

    def session(self, place: Provider, run_id: str, /) -> AbstractAsyncContextManager[_Session]:
        """Open this row's environment, at its address or on a runtime of ``place``."""
        verifier, judging = self.verifier, None
        if self._address == "hud" and verifier is not None and verifier._address is None:  # noqa: SLF001
            verifier = verifier.at("hud")
        if verifier is not None and verifier.runtime_config is not None:
            judging = verifier.session(place, f"{run_id}-verifier")
        elif verifier is not None and verifier._address not in (None, self._address):  # noqa: SLF001
            raise ValueError(
                f"verifier {verifier.slug!r} has an address of its own and no runtime_config, so "
                "it would grade on the run's environment: give it runtime_config={}"
            )
        match self._address:
            case None:
                machine = place(self.env, self.runtime_config, ports=[CONTROL_PORT], nested=True)
                serving = _serving(machine)
            case "hud":
                serving = leased(self.env, self.runtime_config)
            case address:
                serving = nullcontext(Served(address, dialer(address)))
        return _open(serving, run_id, judging)

    @asynccontextmanager
    async def setup(
        self, session: _Session, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AsyncGenerator[Setup]:
        """Set up this row's template; its capabilities are reachable until the block ends."""
        async with session.client.setup(self.id, self.args, observe=observe) as setup:
            served = session.served
            arguments = self.model_dump(mode="json", include={"env", "id", "args"})
            yield setup.model_copy(
                update={"runtime": served.name, "limits": served.limits, "arguments": arguments}
            )

    async def grade(self, session: _Session, rollouts: Sequence[Trace], /) -> list[Grade]:
        """Grade one rollout; with a verifier, its verdict is the grade."""
        if len(rollouts) != 1:
            raise ValueError(f"a HUD task grades one rollout at a time, got {len(rollouts)}")
        own = session.client.grade(self.id, self.args, rollouts[0].content)
        if self.verifier is None:
            return [await own]
        try:
            actor = (await own).model_dump(mode="json")
        except Exception as exc:
            LOGGER.warning("task %r did not grade its own run", self.slug, exc_info=True)
            actor = {"error": f"{type(exc).__name__}: {exc}"}
        judge = session
        if session.judging is not None:
            judge = await session.stack.enter_async_context(session.judging)
        (verdict,) = await self.verifier.grade(judge, rollouts)
        verdict.info["actor"] = actor
        return [verdict]

    @model_validator(mode="after")
    def _check_verifier(self) -> Self:
        verifier = self.verifier
        if verifier is not None and verifier.verifier is not None:
            raise ValueError(f"verifier {verifier.slug!r} cannot have a verifier of its own")
        if verifier is not None and verifier.env != self.env and verifier.runtime_config is None:
            raise ValueError(
                f"verifier {verifier.slug!r} is from environment {verifier.env!r}, not "
                f"{self.env!r}: give it a runtime_config so it gets a runtime of its own"
            )
        return self


@dataclass(frozen=True, slots=True)
class _Session:
    client: HudClient
    served: Served
    judging: AbstractAsyncContextManager[_Session] | None
    stack: AsyncExitStack


@asynccontextmanager
async def _serving(machine: AbstractAsyncContextManager[Runtime]) -> AsyncGenerator[Served]:
    async with machine as runtime:
        yield Served(runtime.name, partial(runtime.connect, CONTROL_PORT), runtime.config.limits)


@asynccontextmanager
async def _open(
    serving: AbstractAsyncContextManager[Served],
    run_id: str,
    judging: AbstractAsyncContextManager[_Session] | None,
) -> AsyncGenerator[_Session]:
    async with serving as served, connect(served, run_id) as client, AsyncExitStack() as stack:
        yield _Session(client, served, judging, stack)
