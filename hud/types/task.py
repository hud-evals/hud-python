from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self, final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializeAsAny,
    field_serializer,
    model_validator,
)
from typing_extensions import TypeVar

from .agent import AgentConfig
from .capability import Action, Capability
from .content import PromptMessage, TextContent
from .runtime import RuntimeConfig, Shell

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from .grade import Grade
    from .runtime import Provider
    from .trace import Observation, Trace


ActionT_co = TypeVar("ActionT_co", bound=Action, covariant=True, default=Action)


class Solution(BaseModel, Generic[ActionT_co]):
    model_config = ConfigDict(extra="forbid", frozen=True)

    actions: list[SerializeAsAny[ActionT_co]] = Field(default_factory=list)
    answer: str | None = None


@final
class Setup(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    prompt: list[PromptMessage]
    capabilities: list[SerializeAsAny[Capability]] = Field(default_factory=list)
    shell: Shell | None = Field(default=None, exclude=True)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
        shell: Shell | None = None,
    ) -> None:
        if isinstance(prompt, str):
            prompt = [PromptMessage(role="user", content=TextContent(text=prompt))]
        super().__init__(prompt=prompt, capabilities=list(capabilities), shell=shell)


class Task(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    agent_config: AgentConfig | None = None
    metadata: dict[str, JsonValue] = {}
    runtime_config: RuntimeConfig | None = None
    solution: Solution | None = None
    verifier: Self | None = None
    then: tuple[Self, ...] = Field(default=(), description="Tasks done after it in the same run")
    min_reward: float | None = Field(default=None, description="A lower reward ends the run")
    reward: Literal["mean", "last"] | None = Field(
        default=None, description="How the run is scored from its tasks; their mean if unset"
    )
    nested_sandbox: ClassVar[bool] = False
    ports: ClassVar[tuple[int, ...]] = ()

    @property
    def address(self) -> str | None:
        """Where the task's environment already runs, for a run that needs no runtime."""
        return None

    @property
    def grading_timeout(self) -> float:
        """How long grading may take, for a provider that decides how long its machine lives."""
        return 0

    @field_serializer("agent_config", "runtime_config")
    def _only_overrides(
        self, value: AgentConfig | RuntimeConfig | None, info: SerializationInfo
    ) -> dict[str, JsonValue] | None:
        if value is None:
            return None
        return value.model_dump(mode="json", exclude_unset=True, context=info.context)

    @abstractmethod
    def session(self, place: Provider, run_id: str, /) -> AbstractAsyncContextManager[Any]:
        """What the run needs, on what ``place`` makes: refuses when called, opens when entered."""

    async def receive(self, session: Any, graded: Any, /) -> None:
        """Take what this verifier needs from ``graded``, the session it grades; here, nothing."""

    @abstractmethod
    def setup(
        self, session: Any, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AbstractAsyncContextManager[Setup]:
        """Set this row up on ``session``; leaving the block ends the agent's access."""

    @abstractmethod
    async def grade(self, session: Any, rollouts: Sequence[Trace], /) -> Sequence[Grade | None]:
        """Grade ``rollouts``, one grade each, or ``None`` where another grades it."""

    @model_validator(mode="after")
    def _leads_its_run(self) -> Self:
        for task in self.then:
            if task.then or task.reward or task.runtime_config not in (None, self.runtime_config):
                raise ValueError(
                    f"task {task.slug!r} follows {self.slug!r}, which alone sets the run's "
                    "runtime_config, reward and then"
                )
        return self

    @model_validator(mode="after")
    def _verifier_has_no_verifier(self) -> Self:
        if self.verifier is not None and self.verifier.verifier is not None:
            raise ValueError(f"verifier {self.verifier.slug!r} cannot have a verifier of its own")
        return self
