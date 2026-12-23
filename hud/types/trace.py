from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeAlias, cast, final

from pydantic import (
    AliasChoices,
    AnyUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from typing_extensions import TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")


class TextContent(BaseModel):
    type: Literal["text"]
    text: str


class ImageContent(BaseModel):
    type: Literal["image"]
    data: str
    mimeType: str


class AudioContent(BaseModel):
    type: Literal["audio"]
    data: str
    mimeType: str


class ResourceLink(BaseModel):
    type: Literal["resource_link"]
    name: str
    title: str | None = None
    uri: AnyUrl
    description: str | None = None
    mimeType: str | None = None
    size: int | None = None


class TextResourceContents(BaseModel):
    uri: AnyUrl
    mimeType: str | None = None
    text: str


class BlobResourceContents(BaseModel):
    uri: AnyUrl
    mimeType: str | None = None
    blob: str


class EmbeddedResource(BaseModel):
    type: Literal["resource"]
    resource: TextResourceContents | BlobResourceContents


ContentBlock: TypeAlias = (
    TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource
)


class PromptMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: ContentBlock


class Tool(BaseModel):
    name: str
    description: str | None = None
    inputSchema: dict[str, Any]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] | str | None = None
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    annotation: str | None = None
    provider_name: str | None = None

    def __str__(self) -> str:
        args_str = ""
        if self.arguments:
            try:
                args_str = json.dumps(self.arguments, separators=(",", ":"))
                if len(args_str) > 60:
                    args_str = args_str[:57] + "..."
            except (TypeError, ValueError):
                args_str = str(self.arguments)[:60]

        s = f"→ {self.name}({args_str})"
        if self.annotation:
            s += f"  # {self.annotation}"
        return s


class ToolResult(BaseModel):
    content: list[ContentBlock]
    structuredContent: dict[str, Any] | None = None
    isError: bool = False
    call_id: str | None = None

    def _get_content_summary(self) -> str:
        content_summary = ""
        if self.content:
            for block in self.content:
                if isinstance(block, TextContent):
                    text = block.text.strip()
                    first_line = text.split("\n")[0] if "\n" in text else text
                    content_summary = first_line
                    break
                elif isinstance(block, ImageContent):
                    content_summary = "📷 Image"
                    break

        if not content_summary and self.structuredContent:
            try:
                content_summary = json.dumps(self.structuredContent, separators=(",", ":"))
            except (TypeError, ValueError):
                content_summary = str(self.structuredContent)

        return content_summary

    def __str__(self) -> str:
        content_summary = self._get_content_summary()

        if self.isError:
            return f"✗ {content_summary}"
        else:
            return f"✓ {content_summary}"


_SUMMARY_SERIALIZATION_CONTEXT = "hud_summary"


class SubScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Name of this subscore component")
    weight: float = Field(
        default=1.0,
        description="Weight of this subscore (for weighted average). "
        "Negative weights represent penalties.",
    )
    value: float = Field(..., ge=0.0, le=1.0, description="Value of this subscore, 0.0 to 1.0")
    children: list[SubScore] | None = Field(
        default=None,
        description="Input subscores this node was combined from",
    )
    info: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("info", "metadata"),
        description="Grader-specific details recorded on the evaluation span",
    )

    @model_serializer(mode="wrap")
    def _serialize(
        self,
        handler: SerializerFunctionWrapHandler,
        serialization_info: SerializationInfo,
    ) -> dict[str, Any]:
        data = cast("dict[str, Any]", handler(self))
        if (serialization_info.context or {}).get(_SUMMARY_SERIALIZATION_CONTEXT):
            data.pop("info", None)
        return data

    def to_summary(self) -> dict[str, Any]:
        """Serialize the score breakdown without span-only info."""
        return self.model_dump(
            mode="json",
            context={_SUMMARY_SERIALIZATION_CONTEXT: True},
        )


class Grade(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    reward: float = Field(default=0.0, alias="score", strict=True, allow_inf_nan=False)
    done: bool = True
    content: str | None = None
    info: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = Field(default=False, alias="isError")
    subscores: list[SubScore] | None = None

    @model_validator(mode="after")
    def _states_its_reward(self) -> Grade:
        if self.model_extra and "reward" in self.model_extra:
            raise ValueError("a grade's reward is 'score'; 'reward' is not a grade key")
        if "reward" in self.model_fields_set or self.is_error:
            return self
        keys = sorted(self.model_fields_set)
        raise ValueError(
            f"a grade needs a reward ('score'); got keys {keys}. A run that could not "
            "be graded is Grade(is_error=True, content=...)"
        )

    @model_validator(mode="after")
    def _subscores_explain_reward(self) -> Grade:
        if not self.subscores:
            return self
        weighted = sum(subscore.value * subscore.weight for subscore in self.subscores)
        if abs(weighted - self.reward) > 0.01:
            raise ValueError(
                f"subscores don't explain the reward: value x weight sums to {weighted:.4f}, "
                f"the reward is {self.reward:.4f}; set the reward to the weighted sum, or the "
                "weights to what the reward used"
            )
        return self

    def to_summary(self) -> dict[str, Any]:
        """The frame the platform records, without ``info`` at any level."""
        frame = self.model_dump(mode="json", exclude={"info"})
        if self.subscores is not None:
            frame["subscores"] = [subscore.to_summary() for subscore in self.subscores]
        return frame

    @classmethod
    def ungraded(cls) -> Grade:
        return cls(is_error=True, content="not graded")


STEP_SCHEMA = "hud.step.v2"

StepSource: TypeAlias = Literal["user", "agent", "tool", "task", "subagent", "system"]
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
    schema_tag: ClassVar[str] = STEP_SCHEMA

    step_id: int | None = None
    source: SourceT_co

    messages: list[PromptMessage] = Field(default_factory=list[PromptMessage])
    task_call: TaskCall | None = None

    error: str | None = None
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    extra: dict[str, JsonValue] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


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

    @classmethod
    def failed(cls, error: str) -> Trace:
        """The trace of an evaluation that failed before it started."""
        return cls(status="error", steps=[Step(source="system", error=error)])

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
