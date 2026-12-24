from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypeAlias, final

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializeAsAny,
    model_validator,
)
from typing_extensions import TypeVar

from .content import PromptMessage, ToolCall, ToolResult
from .grade import Grade

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")


StepSource: TypeAlias = Literal["user", "agent", "tool", "task", "system"]
SourceT_co = TypeVar("SourceT_co", covariant=True, default=StepSource)


class TaskCall(BaseModel):
    """The task call a ``task`` step records: ``setup`` or ``evaluate`` (``tasks.grade``)."""

    phase: Literal["setup", "evaluate"]
    name: str
    arguments: JsonValue = None
    result: JsonValue = None


class Step(BaseModel, Generic[SourceT_co]):
    """One ordered interaction unit in a task run — the shared skeleton."""

    # The platform's serializer registry dispatches on this tag.
    schema_tag: ClassVar[str] = "hud.step.v2"

    step_id: int | None = None
    source: SourceT_co

    messages: list[PromptMessage] = Field(default_factory=list[PromptMessage])
    task_call: TaskCall | None = None

    error: str | None = None
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    extra: dict[str, JsonValue] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


FinishReason: TypeAlias = Literal["stop", "length", "tool_calls", "refusal", "error"]


class Sample(BaseModel):
    """One generation's prompt and output tokens, recorded only by trainable backends."""

    prompt_token_ids: list[int] = Field(default_factory=list[int])
    output_token_ids: list[int] = Field(default_factory=list[int])
    output_logprobs: list[float] = Field(default_factory=list[float])


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    cost_usd: float | None = None


class AgentStep(Step[StepSource]):
    """One model output: one LLM call, or one streamed item from a CLI agent."""

    source: StepSource = "agent"

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])
    finish_reason: FinishReason | None = None
    refusal: str | None = None
    raw: JsonValue = None

    model: str | None = None
    usage: Usage | None = None
    sample: Sample | None = None


class ToolStep(Step[StepSource]):
    """One tool call and its result."""

    source: StepSource = "tool"
    call: ToolCall | None = None
    result: ToolResult | None = None


TraceStatus: TypeAlias = Literal["completed", "error", "cancelled", "timeout"]


@final
@dataclass(frozen=True, slots=True)
class Observation:
    """One schema-tagged record of a run; exported as a span named ``name``."""

    name: str
    schema: str
    payload: dict[str, JsonValue]
    started_at: AwareDatetime
    ended_at: AwareDatetime | None = None
    error: str | None = None


class Trace(BaseModel):
    steps: list[SerializeAsAny[Step]] = Field(default_factory=list[Step])

    status: TraceStatus | None = None
    content: str | None = Field(default=None)
    grade: Grade = Field(default_factory=Grade.ungraded)

    extra: dict[str, JsonValue] = Field(default_factory=dict)

    trace_id: str | None = Field(default=None)
    job_id: str | None = None
    group_id: str | None = None
    slug: str | None = None
    runtime: str | None = None

    model_config = ConfigDict(extra="forbid")

    @property
    def reward(self) -> float:
        return self.grade.reward

    def final(self, get: Callable[[Step], T | None]) -> T | None:
        """The newest step's non-``None`` answer to ``get``; falsy answers count."""
        return next(
            (value for step in reversed(self.steps) if (value := get(step)) is not None),
            None,
        )

    def collect(self, get: Callable[[Step], T | None]) -> list[T]:
        """Every step's non-``None`` answer to ``get``, in step order."""
        return [value for step in self.steps if (value := get(step)) is not None]

    @property
    def is_error(self) -> bool:
        return self.status in ("error", "timeout")

    @property
    def error(self) -> str | None:
        return self.final(lambda step: step.error)

    @model_validator(mode="after")
    def _number_steps(self) -> Trace:
        for index, step in enumerate(self.steps, start=1):
            step.step_id = index
        return self

    def record(self, step: Step) -> None:
        """Number and append one step; callers stamp its ``started_at``."""
        step.step_id = len(self.steps) + 1
        if step.ended_at is None:
            step.ended_at = datetime.now(UTC)
        self.steps.append(step)


@dataclass
class Run:
    """What an agent sees of one task besides its ``__call__`` arguments: the trace it writes."""

    trace: Trace
    export: Callable[[Observation], None]

    def record(self, step: Step) -> None:
        """Append ``step`` to the trace and export it."""
        self.trace.record(step)
        self.export(
            Observation(
                name=f"step.{step.source}",
                schema=step.schema_tag,
                payload=step.model_dump(mode="json", exclude_none=True),
                started_at=step.started_at or datetime.now(UTC),
                ended_at=step.ended_at,
                error=step.error,
            )
        )
