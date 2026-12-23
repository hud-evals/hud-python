from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, cast

from typing_extensions import TypeVar

from hud.agents.types import AgentConfig

if TYPE_CHECKING:
    from pydantic import JsonValue

    from hud.types.trace import Run

ConfigT_co = TypeVar("ConfigT_co", bound=AgentConfig, covariant=True, default=AgentConfig)


class Agent(ABC, Generic[ConfigT_co]):
    """Drives a live ``Run``, recording its trajectory and final answer."""

    config_cls: ClassVar[type[AgentConfig]] = AgentConfig
    config: ConfigT_co

    def __init__(self, config: ConfigT_co | None = None) -> None:
        self.config = config or cast("ConfigT_co", self.config_cls())

    @abstractmethod
    async def __call__(self, run: Run, *args: Any, **kwargs: Any) -> None:
        """Fill ``run.trace`` with the trajectory and final answer."""

    def dump(self) -> dict[str, JsonValue]:
        return self.config.model_dump(mode="json")

    @classmethod
    def load(cls, data: dict[str, JsonValue]) -> Self:
        return cls(cast("ConfigT_co", cls.config_cls.model_validate(data)))
