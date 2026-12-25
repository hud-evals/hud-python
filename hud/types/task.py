from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self, final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializeAsAny,
    field_serializer,
    model_validator,
)

from .agent import AgentConfig
from .capability import Action, Capability
from .content import PromptMessage, TextContent
from .runtime import RuntimeConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from .grade import Grade
    from .runtime import Runtime
    from .trace import Observation, Trace


@final
class Setup(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt: list[PromptMessage]
    capabilities: list[SerializeAsAny[Capability]] = Field(default_factory=list)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
    ) -> None:
        if isinstance(prompt, str):
            prompt = [PromptMessage(role="user", content=TextContent(type="text", text=prompt))]
        super().__init__(prompt=prompt, capabilities=list(capabilities))


class File(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    path: str = Field(pattern=r"^/")
    content: bytes
    executable: bool = False


class Solution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    files: list[File] = Field(default_factory=list[File])
    actions: list[Action]
    answer: str | None = None


class Task(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    agent_config: AgentConfig | None = None
    metadata: dict[str, JsonValue] = {}
    runtime_config: RuntimeConfig | None = None
    solution: Solution | None = None
    verifier: Task | None = None

    @field_serializer("agent_config", "runtime_config")
    def _only_overrides(
        self, value: AgentConfig | RuntimeConfig | None
    ) -> dict[str, JsonValue] | None:
        if value is None:
            return None
        return value.model_dump(mode="json", exclude_unset=True)

    @abstractmethod
    def session(self, runtime: Runtime, run_id: str, /) -> AbstractAsyncContextManager[Any]:
        """Open what ``setup`` and ``grade`` need of ``runtime`` for the run ``run_id``."""

    @abstractmethod
    def setup(
        self, session: Any, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set this row up on ``session``; leaving the block ends the agent's access."""

    @abstractmethod
    async def grade(self, session: Any, rollouts: Sequence[Trace], /) -> list[Grade]:
        """Grade ``rollouts`` against this row, one grade each."""

    @model_validator(mode="after")
    def _verifier_has_no_verifier(self) -> Self:
        if self.verifier is not None and self.verifier.verifier is not None:
            raise ValueError(f"verifier {self.verifier.slug!r} cannot have a verifier of its own")
        return self
