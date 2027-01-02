from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, final

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializeAsAny,
)
from typing_extensions import TypeVar

from .content import PromptMessage
from .grade import Grade

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_tag: ClassVar[str] = "hud.step.v2"

    source: str
    error: str | None = None
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    extra: dict[str, JsonValue] = Field(default_factory=dict)


class TaskCall(BaseModel):
    phase: Literal["setup", "evaluate"]
    name: str
    arguments: JsonValue = None
    result: JsonValue = None


class TaskStep(Step):
    source: Literal["task"] = "task"
    task_call: TaskCall


class UserStep(Step):
    source: Literal["user"] = "user"
    messages: list[PromptMessage]


class SystemStep(Step):
    source: Literal["system"] = "system"


StepT = TypeVar("StepT", bound=Step, default=Step)


type TraceStatus = Literal["completed", "error", "cancelled", "timeout"]

type ErrorSource = Literal["user", "platform", "provider"]


class Failure(BaseModel):
    """HUD's classification of an error: its stable code and who is at fault."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    source: ErrorSource


@final
@dataclass(frozen=True, slots=True)
class Observation:
    name: str
    schema: str
    payload: dict[str, JsonValue]
    started_at: AwareDatetime
    ended_at: AwareDatetime | None = None
    error: str | None = None


class Trace(BaseModel, Generic[StepT]):
    steps: list[SerializeAsAny[StepT]] = Field(default_factory=list)

    status: TraceStatus | None = None
    failure: Failure | None = None
    content: str | None = Field(default=None)
    grade: Grade | None = None

    agent: dict[str, JsonValue] | None = None
    extra: dict[str, JsonValue] = Field(default_factory=dict)

    trace_id: str | None = Field(default=None)
    job_id: str | None = None
    group_id: str | None = None
    slug: str | None = None
    runtime: str | None = None

    model_config = ConfigDict(extra="forbid")

    @property
    def reward(self) -> float | None:
        return None if self.grade is None else self.grade.reward

    def final(self, get: Callable[[StepT], T | None]) -> T | None:
        """The newest step's non-``None`` answer to ``get``; falsy answers count."""
        return next(
            (value for step in reversed(self.steps) if (value := get(step)) is not None),
            None,
        )

    def collect(self, get: Callable[[StepT], T | None]) -> list[T]:
        """Every step's non-``None`` answer to ``get``, in step order."""
        return [value for step in self.steps if (value := get(step)) is not None]

    @property
    def is_error(self) -> bool:
        return self.status in ("error", "timeout")

    @property
    def error(self) -> str | None:
        return self.final(lambda step: step.error)
