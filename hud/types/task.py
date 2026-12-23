from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, Self, TypeVar

from pydantic import BaseModel, JsonValue, model_validator

from .runtime import RuntimeConfig
from .solution import Solution

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from .capability import Setup
    from .runtime import Runtime
    from .trace import Grade, Observation, Trace


class Task(BaseModel, ABC, frozen=True, extra="forbid"):
    """A row of a taskset; its class is its format and opens its sessions."""

    slug: str
    agent_config: dict[str, Any] | None = None
    metadata: dict[str, JsonValue] = {}
    runtime_config: RuntimeConfig | None = None
    solution: Solution | None = None
    verifier: Task | None = None

    @classmethod
    @abstractmethod
    def session(cls, runtime: Runtime, /) -> AbstractAsyncContextManager[EnvironmentSession[Self]]:
        """Open one session on ``runtime``; rows go into its ``setup`` and ``grade``."""

    @model_validator(mode="after")
    def _verifier_has_no_verifier(self) -> Self:
        if self.verifier is not None and self.verifier.verifier is not None:
            raise ValueError(f"verifier {self.verifier.slug!r} cannot have a verifier of its own")
        return self


_TaskT_contra = TypeVar("_TaskT_contra", bound=Task, contravariant=True)


class EnvironmentSession(Protocol[_TaskT_contra]):
    """One session on a placed environment: sets up and grades rows of its format."""

    @property
    def id(self) -> str:
        """The session's id; rollout moves a session's files between runtimes by it."""

    def setup(
        self, task: _TaskT_contra, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set ``task`` up on this session; yields its prompt and capabilities."""

    async def grade(self, task: _TaskT_contra, rollouts: Sequence[Trace]) -> list[Grade]:
        """Grade ``rollouts`` against ``task``, one grade each."""
