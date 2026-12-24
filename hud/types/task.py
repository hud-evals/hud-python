from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, Field, JsonValue, field_serializer, model_validator

from .agent import AgentConfig
from .runtime import RuntimeConfig
from .solution import Solution

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from .environment import EnvironmentSession
    from .runtime import Runtime


class Task(BaseModel, ABC, frozen=True, extra="forbid"):
    """A row of a taskset; its class is its format and opens its sessions."""

    slug: str
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    agent_config: AgentConfig | None = None
    metadata: dict[str, JsonValue] = {}
    runtime_config: RuntimeConfig | None = None
    solution: Solution | None = None
    verifier: Task | None = None

    @field_serializer("agent_config")
    def _only_overrides(self, value: AgentConfig | None) -> dict[str, JsonValue] | None:
        return None if value is None else value.model_dump(mode="json", exclude_unset=True)

    @classmethod
    @abstractmethod
    def session(cls, runtime: Runtime, /) -> AbstractAsyncContextManager[EnvironmentSession[Self]]:
        """Open one session on ``runtime``; rows go into its ``setup`` and ``grade``."""

    @model_validator(mode="after")
    def _verifier_has_no_verifier(self) -> Self:
        if self.verifier is not None and self.verifier.verifier is not None:
            raise ValueError(f"verifier {self.verifier.slug!r} cannot have a verifier of its own")
        return self
