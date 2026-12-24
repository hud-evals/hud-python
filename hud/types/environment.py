from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, TypeVar, final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .capability import Capability
from .content import PromptMessage, TextContent
from .task import Task

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from .grade import Grade
    from .trace import Observation, Trace


@final
class Setup(BaseModel):
    """What a run's setup hands it: the prompt and the run's capabilities."""

    model_config = ConfigDict(frozen=True)

    prompt: list[PromptMessage]
    capabilities: list[Capability] = Field(default_factory=list)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
    ) -> None:
        super().__init__(prompt=prompt, capabilities=list(capabilities))

    @field_validator("prompt", mode="before")
    @classmethod
    def _text_prompt(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [PromptMessage(role="user", content=TextContent(type="text", text=value))]
        return value


_TaskT_contra = TypeVar("_TaskT_contra", bound=Task, contravariant=True)


class EnvironmentSession(Protocol[_TaskT_contra]):
    """What every environment implements: one session that sets up and grades rows of its format."""

    @property
    def id(self) -> str:
        """The session's id; rollout moves a session's files between runtimes by it."""

    def setup(
        self, task: _TaskT_contra, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set ``task`` up on this session; yields its prompt and capabilities."""

    async def grade(self, task: _TaskT_contra, rollouts: Sequence[Trace]) -> list[Grade]:
        """Grade ``rollouts`` against ``task``, one grade each."""
