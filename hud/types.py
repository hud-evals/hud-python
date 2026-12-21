from __future__ import annotations

import json
import os
import re
import sys
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeAlias, cast, final
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    AliasChoices,
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing_extensions import TypeVar

from hud.utils.serialization import JsonObject
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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


ClientT_co = TypeVar("ClientT_co", covariant=True, default=Any)


def _normalize_url(url: str, *, default_scheme: str, default_port: int | None) -> str:
    s = url if "://" in url else f"{default_scheme}://{url}"
    parts = urlsplit(s)
    if parts.scheme == "":
        raise ValueError(f"invalid URL (no scheme): {url!r}")
    if parts.hostname is None:
        raise ValueError(f"invalid URL (no host): {url!r}")
    if parts.port is None and default_port is not None:
        userinfo = f"{parts.netloc.rpartition('@')[0]}@" if "@" in parts.netloc else ""
        hostname = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        return urlunsplit(
            (
                parts.scheme,
                f"{userinfo}{hostname}:{default_port}",
                parts.path,
                parts.query,
                parts.fragment,
            )
        )
    return s


@pydantic_dataclass(frozen=True)
class Capability(Generic[ClientT_co]):
    name: str
    protocol: str
    url: str
    params: dict[str, Any] = Field(default_factory=dict)
    env_url: str = ""
    observations: dict[str, str] = Field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.env_url:
            object.__setattr__(self, "env_url", self.url)
        if self.protocol == "mcp" and "transport" not in self.params:
            scheme = urlsplit(self.url).scheme
            transport = "websocket" if scheme in {"ws", "wss"} else "streamable-http"
            object.__setattr__(self, "params", {**self.params, "transport": transport})

    @model_serializer
    def _as_published(self) -> dict[str, Any]:
        published: dict[str, Any] = {
            "name": self.name,
            "protocol": self.protocol,
            "url": self.env_url,
            "params": self.params,
        }
        if self.observations:
            published["observations"] = self.observations
        return published

    @classmethod
    def ssh(
        cls,
        *,
        name: str = "shell",
        url: str,
        user: str = "agent",
        host_pubkey: str,
        client_key: str | None = None,
        client_key_path: str | os.PathLike[str] | None = None,
        shell: str | None = None,
        cwd: str | None = None,
        isolation: Literal["bwrap", "none"] | None = None,
        process_connections: bool = False,
    ) -> Capability:
        """``ssh``: an SSH daemon with publickey auth."""
        normalized = _normalize_url(url, default_scheme="ssh", default_port=22)
        if shell is None:
            shell = "cmd" if sys.platform == "win32" else "bash"
        params: dict[str, Any] = {"user": user, "host_pubkey": host_pubkey, "shell": shell}
        if client_key is not None:
            params["client_key"] = client_key
        if client_key_path is not None:
            params["client_key_path"] = os.fspath(client_key_path)
        if cwd is not None:
            params["cwd"] = cwd
        if isolation is not None:
            params["isolation"] = isolation
        if process_connections:
            params["process_connections"] = True
        return Capability(name=name, protocol="ssh", url=normalized, params=params)

    @classmethod
    def rfb(
        cls,
        *,
        name: str = "screen",
        url: str,
        password: str | None = None,
        display: int = 0,
    ) -> Capability:
        """``rfb``: a VNC/RFB server; a URL without a port gets ``5900 + display``."""
        normalized = _normalize_url(url, default_scheme="rfb", default_port=5900 + display)
        params: dict[str, Any] = {"display": display}
        if password is not None:
            params["password"] = password
        return Capability(name=name, protocol="rfb", url=normalized, params=params)

    @classmethod
    def mcp(
        cls,
        *,
        name: str = "tools",
        url: str,
        auth_token: str | None = None,
        transport: Literal["sse", "streamable-http", "websocket"] | None = None,
    ) -> Capability:
        m = re.match(r"^([a-zA-Z][a-zA-Z0-9+\-.]*):", url)
        if m and "://" not in url:
            raise ValueError(
                f"mcp: only ws/wss/http/https URLs are supported, got {m.group(1)!r}",
            )
        normalized = _normalize_url(url, default_scheme="ws", default_port=None)
        scheme = urlsplit(normalized).scheme
        if scheme not in {"ws", "wss", "http", "https"}:
            raise ValueError(
                f"mcp: only ws/wss/http/https URLs are supported, got {scheme!r}",
            )
        if transport == "websocket" and scheme not in {"ws", "wss"}:
            raise ValueError("mcp websocket transport requires a ws:// or wss:// URL")
        if transport in {"sse", "streamable-http"} and scheme not in {"http", "https"}:
            raise ValueError(f"mcp {transport} transport requires an http:// or https:// URL")
        if transport is None:
            transport = "websocket" if scheme in {"ws", "wss"} else "streamable-http"
        normalized = _normalize_url(
            normalized,
            default_scheme="ws",
            default_port=443 if scheme in {"https", "wss"} else 80,
        )
        params: dict[str, Any] = {"transport": transport}
        if auth_token is not None:
            params["auth_token"] = auth_token
        return Capability(name=name, protocol="mcp", url=normalized, params=params)


@final
class Setup(BaseModel):
    """What a run's setup hands it: the prompt and the run's capabilities."""

    model_config = ConfigDict(frozen=True)

    prompt: list[PromptMessage]
    capabilities: list[Capability] = Field(default_factory=list)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
    ) -> None:
        super().__init__(prompt=prompt, capabilities=list(capabilities))

    @field_validator("prompt", mode="before")
    @classmethod
    def _text_prompt(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [PromptMessage(role="user", content=TextContent(type="text", text=value))]
        return value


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
    started_at: str | None = None
    ended_at: str | None = None
    extra: JsonObject = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


TraceStatus: TypeAlias = Literal["completed", "error", "cancelled", "timeout"]


@final
@dataclass(frozen=True, slots=True)
class Observation:
    """One schema-tagged record a session makes of a run; exported as a span named ``name``."""

    name: str
    schema: str
    payload: JsonObject
    started_at: str


class Trace(BaseModel):
    steps: list[SerializeAsAny[Step]] = Field(default_factory=list[Step])

    status: TraceStatus | None = None
    content: str | None = Field(default=None)
    grade: Grade = Field(default_factory=Grade.ungraded)

    extra: JsonObject = Field(default_factory=dict)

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
            step.ended_at = now_iso()
        self.steps.append(step)
