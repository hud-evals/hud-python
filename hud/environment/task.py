from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Annotated, Any, Self

from pydantic import ConfigDict, Field, model_validator

from hud.capabilities import Command, MCPCall
from hud.types.task import Solution, Task

from .client import HudClient, connect

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.grade import Grade
    from hud.types.runtime import Runtime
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
    environment: Environment | None = Field(default=None, exclude=True, repr=False)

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

    def session(self, runtime: Runtime, run_id: str, /) -> AbstractAsyncContextManager[HudClient]:
        """Open a session on the HUD environment ``runtime`` serves."""
        return connect(runtime, run_id)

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
    def _foreign_verifier_needs_a_runtime(self) -> Self:
        verifier = self.verifier
        if verifier is not None and verifier.env != self.env and verifier.runtime_config is None:
            raise ValueError(
                f"verifier {verifier.slug!r} is from environment {verifier.env!r}, not "
                f"{self.env!r}: give it a runtime_config so it gets a runtime of its own"
            )
        return self
