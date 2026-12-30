from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializeAsAny,
    field_serializer,
)
from typing_extensions import TypeVar

from .agent import AgentConfig
from .capability import Action, Capability
from .content import PromptMessage, TextContent
from .runtime import RuntimeConfig, RuntimeLimits

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from .grade import Grade
    from .runtime import Provider
    from .trace import Observation, Trace


@final
class Setup(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt: list[PromptMessage]
    capabilities: list[SerializeAsAny[Capability]] = Field(default_factory=list)
    runtime: str | None = Field(default=None, exclude=True)
    limits: RuntimeLimits | None = Field(default=None, exclude=True)
    arguments: dict[str, JsonValue] = Field(default_factory=dict, exclude=True)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
    ) -> None:
        if isinstance(prompt, str):
            prompt = [PromptMessage(role="user", content=TextContent(text=prompt))]
        super().__init__(prompt=prompt, capabilities=list(capabilities))


ActionT_co = TypeVar("ActionT_co", bound=Action, covariant=True, default=Action)


class Solution(BaseModel, Generic[ActionT_co]):
    model_config = ConfigDict(extra="forbid", frozen=True)

    actions: list[SerializeAsAny[ActionT_co]] = Field(default_factory=list)
    answer: str | None = None


class Task(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    agent_config: AgentConfig | None = None
    metadata: dict[str, JsonValue] = {}
    runtime_config: RuntimeConfig | None = None
    solution: Solution | None = None

    @field_serializer("agent_config", "runtime_config")
    def _only_overrides(
        self, value: AgentConfig | RuntimeConfig | None, info: SerializationInfo
    ) -> dict[str, JsonValue] | None:
        if value is None:
            return None
        return value.model_dump(mode="json", exclude_unset=True, context=info.context)

    @abstractmethod
    def session(self, place: Provider, run_id: str, /) -> AbstractAsyncContextManager[Any]:
        """Open what ``setup`` and ``grade`` need for run ``run_id``, on runtimes of ``place``."""

    @abstractmethod
    def setup(
        self, session: Any, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set this row up on ``session``; leaving the block ends the agent's access."""

    @abstractmethod
    async def grade(self, session: Any, rollouts: Sequence[Trace], /) -> list[Grade]:
        """Grade ``rollouts`` against this row, one grade each."""
