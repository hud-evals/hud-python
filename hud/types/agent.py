from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Self,
    TypeAlias,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    model_validator,
)
from typing_extensions import TypeVar

from .capability import Capability
from .content import PromptMessage, TextContent
from .trace import Run

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import JsonValue

    from .environment import Setup


class AgentConfig(BaseModel):
    """Settings for an agent; each kind of agent names the ones it has by subclassing."""

    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def _only_named_settings(self) -> Self:
        if type(self) is not AgentConfig:
            self._require(self.model_extra or ())
        return self

    def _require(self, names: Iterable[str]) -> None:
        if lacking := sorted(set(names) - type(self).model_fields.keys()):
            raise ValueError(f"{type(self).__name__} has no {', '.join(lacking)}")

    def with_overrides(self, override: AgentConfig) -> Self:
        """These settings with the ones ``override`` sets on top."""
        changes = override.model_dump(exclude_unset=True)
        self._require(changes)
        return type(self).model_validate({**self.model_dump(), **changes})


ConfigT_co = TypeVar("ConfigT_co", bound=AgentConfig, covariant=True, default=AgentConfig)
Argument: TypeAlias = str | list[PromptMessage] | Capability | list[Capability] | None


class Agent(ABC, Generic[ConfigT_co]):
    """Drives a live ``Run``; the types of ``__call__``'s parameters choose what a run gives it."""

    config_cls: ClassVar[type[AgentConfig]] = AgentConfig
    config: ConfigT_co

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__call__ is not Agent.__call__:
            _parameters(cls)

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


def _parameters(agent: type[Agent]) -> list[tuple[str, object, type[Capability] | None]]:
    hints = get_type_hints(agent.__call__, localns={"Run": Run})
    parameters: list[tuple[str, object, type[Capability] | None]] = []
    for name, parameter in list(inspect.signature(agent.__call__).parameters.items())[2:]:
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise TypeError(
                f"{agent.__name__}.__call__: {name!r} is {parameter.kind.description}; "
                "a run passes each parameter by name, so declare it as an ordinary one"
            )
        hint = hints.get(name)
        kind = next((t for t in (hint, *get_args(hint)) if get_origin(t) is Capability), None)
        allowed = (str, list[PromptMessage]) if kind is None else (kind, kind | None, list[kind])
        if hint not in allowed:
            raise TypeError(
                f"{agent.__name__}.__call__: {name!r} is {hint!r}; a parameter takes str, "
                "list[PromptMessage], Capability[Client], Capability[Client] | None "
                "or list[Capability[Client]]"
            )
        parameters.append((name, hint, kind))
    return parameters


def call_arguments(agent: Agent, setup: Setup) -> dict[str, Argument]:
    """What ``agent`` takes after ``run``; ``ValueError`` when ``setup`` cannot supply it."""
    owner = type(agent).__name__
    arguments: dict[str, Argument] = {}
    for name, hint, kind in _parameters(type(agent)):
        if hint == list[PromptMessage]:
            arguments[name] = setup.prompt
            continue
        if kind is None:
            match setup.prompt:
                case [PromptMessage(role="user", content=TextContent(text=text))]:
                    arguments[name] = text
                    continue
            turns = ", ".join(f"{m.role} {m.content.type}" for m in setup.prompt) or "empty"
            raise ValueError(f"{owner} takes one user text turn; the task's prompt is {turns}")
        protocol = get_args(kind)[0].protocol
        matches = [c for c in setup.capabilities if c.protocol == protocol]
        if get_origin(hint) is list:
            arguments[name] = matches
        elif len(matches) == 1 or (hint != kind and not matches):
            arguments[name] = matches[0] if matches else None
        else:
            wanted = "exactly one" if hint == kind else "at most one"
            published = ", ".join(f"{c.name} ({c.protocol})" for c in setup.capabilities)
            raise ValueError(
                f"{owner} needs {wanted} {protocol} capability for {name!r}; "
                f"the environment publishes {published or 'nothing'}"
            )
    return arguments
