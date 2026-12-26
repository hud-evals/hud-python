from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from types import get_original_bases
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Self,
    cast,
    get_args,
)

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator
from typing_extensions import TypeVar

from .trace import Observation

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import JsonValue

    from .trace import Step, Trace


class AgentConfig(BaseModel, extra="allow", hide_input_in_errors=True):
    def with_overrides(self, override: AgentConfig) -> Self:
        changes = override.model_dump(exclude_unset=True)
        return type(self).model_validate(self.model_dump() | changes)


class SystemPrompt(BaseModel):
    """Text added to the agent's own system prompt, or used in its place with ``replace``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    replace: bool = False

    @model_validator(mode="before")
    @classmethod
    def _from_text(cls, value: object) -> object:
        return {"text": value} if isinstance(value, str) else value

    @model_serializer
    def _as_written(self) -> str | dict[str, str | bool]:
        return {"text": self.text, "replace": True} if self.replace else self.text


@dataclass
class Run:
    trace: Trace
    export: Callable[[Observation], None]

    def record(self, step: Step) -> None:
        ended_at = step.ended_at or datetime.now(UTC)
        started_at = step.started_at or ended_at
        step = step.model_copy(update={"started_at": started_at, "ended_at": ended_at})
        self.trace.steps.append(step)
        position = len(self.trace.steps)
        self.export(
            Observation(
                name=f"step.{step.source}",
                schema=step.schema_tag,
                payload={"step_id": position, **step.model_dump(mode="json", exclude_none=True)},
                started_at=started_at,
                ended_at=ended_at,
                error=step.error,
            )
        )


ConfigT_co = TypeVar("ConfigT_co", bound=AgentConfig, covariant=True, default=AgentConfig)


class Agent(ABC, Generic[ConfigT_co]):
    config_cls: ClassVar[type[AgentConfig]] = AgentConfig
    config: ConfigT_co

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        for argument in (a for base in get_original_bases(cls) for a in get_args(base)):
            config = argument.__bound__ if isinstance(argument, TypeVar) else argument
            if isinstance(config, type) and issubclass(config, AgentConfig):
                cls.config_cls = config

    def __init__(self, config: ConfigT_co | None = None) -> None:
        self.config = config or cast("ConfigT_co", self.config_cls())

    @abstractmethod
    async def __call__(self, run: Run, *args: Any, **kwargs: Any) -> None: ...

    def dump(self) -> dict[str, JsonValue]:
        return self.config.model_dump(mode="json")

    @classmethod
    def load(cls, data: dict[str, JsonValue]) -> Self:
        return cls(cast("ConfigT_co", cls.config_cls.model_validate(data)))
