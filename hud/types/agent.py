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

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing_extensions import TypeVar

from .trace import Observation

if TYPE_CHECKING:
    from collections.abc import Callable

    from .trace import Step, Trace


class AgentConfig(BaseModel):
    """An agent's settings: the fields its class declares, and any other as a JSON value."""

    model_config = ConfigDict(
        extra="allow",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
        hide_input_in_errors=True,
    )
    __pydantic_extra__: dict[str, JsonValue] = Field(  # ty: ignore[incompatible-mutable-override]
        init=False
    )

    def with_overrides(self, override: AgentConfig) -> Self:
        changes = {name: value for name, value in override if name in override.model_fields_set}
        return type(self).model_validate(dict(self) | changes)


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
        """This agent as JSON: the name of its class, and its settings."""
        settings = self.config.model_dump(mode="json")
        return {"type": type(self).__name__, "config": settings}

    @classmethod
    def load(cls, saved: dict[str, JsonValue]) -> Self:
        """The agent that ``dump`` returned as ``saved``."""
        if saved["type"] != cls.__name__:
            raise ValueError(f"{cls.__name__} cannot load a saved {saved['type']}")
        return cls(cast("ConfigT_co", cls.config_cls.model_validate(saved["config"])))
