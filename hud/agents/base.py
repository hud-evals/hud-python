from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, cast

from typing_extensions import TypeVar

from hud.agents.types import AgentConfig

if TYPE_CHECKING:
    from hud.eval.run import Run
    from hud.utils.serialization import JsonObject

ConfigT_co = TypeVar("ConfigT_co", bound=AgentConfig, covariant=True, default=AgentConfig)


class Agent(ABC, Generic[ConfigT_co]):
    """Drives a live ``Run``, recording its trajectory and final answer.

    The parameters of ``__call__`` after ``run`` are its contract (see ``Run``). The rollout reads
    their annotations at runtime, so every type they name other than ``Run`` must be imported at
    runtime in the agent's module. One instance drives many concurrent rollouts; ``config`` is the identity ``dump`` and ``load`` round-trip.
    """

    config_cls: ClassVar[type[AgentConfig]] = AgentConfig
    config: ConfigT_co

    def __init__(self, config: ConfigT_co | None = None) -> None:
        self.config = config or cast("ConfigT_co", self.config_cls())

    @abstractmethod
    async def __call__(self, run: Run, *args: Any, **kwargs: Any) -> None:
        """Fill ``run.trace`` with the trajectory and final answer."""

    def dump(self) -> JsonObject:
        return self.config.model_dump(mode="json")

    @classmethod
    def load(cls, data: JsonObject) -> Self:
        return cls(cast("ConfigT_co", cls.config_cls.model_validate(data)))
