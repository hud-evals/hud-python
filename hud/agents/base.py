"""Agent ABC: the rollout contract."""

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
    """Drives a live ``Run`` by recording its trajectory and final answer.

    The annotation of ``__call__``'s ``run`` is the agent's contract: ``Run[P, I]``, with
    ``P`` the prompt it takes (``str``, one user text turn, or ``Prompt``, turns) and ``I``
    the ``Inputs`` it needs. The rollout resolves both before ``__call__`` and refuses a task
    that cannot supply them.

    Stateless across runs, so one instance drives many concurrent rollouts; the caller owns
    status, cancellation and grading. ``config`` is the serializable identity ``dump`` and
    ``load`` round-trip, and subclasses set ``config_cls`` to their config type.
    """

    config_cls: ClassVar[type[AgentConfig]] = AgentConfig
    config: ConfigT_co

    def __init__(self, config: ConfigT_co | None = None) -> None:
        self.config = config or cast("ConfigT_co", self.config_cls())

    @abstractmethod
    async def __call__(self, run: Run, *args: Any, **kwargs: Any) -> None:
        """Fill ``run.trace`` with the trajectory and final answer.

        The parameters after ``run`` are what the agent takes; see ``Run``.
        """

    def dump(self) -> JsonObject:
        return self.config.model_dump(mode="json")

    @classmethod
    def load(cls, data: JsonObject) -> Self:
        return cls(cast("ConfigT_co", cls.config_cls.model_validate(data)))
