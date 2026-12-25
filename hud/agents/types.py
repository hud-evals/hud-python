from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

from hud.capabilities.rfb import ScreenshotEncoding
from hud.types.agent import AgentConfig
from hud.types.capability import Action
from hud.types.content import ToolCall, ToolResult
from hud.types.trace import Step

ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]
ReasoningEffort = Literal["none", "minimal"] | ClaudeEffort
ShellVariableName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
PiExtensionFile = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+\.(ts|js)$")]

FinishReason = Literal["stop", "length", "tool_calls", "refusal", "error"]


class Sample(BaseModel):
    prompt_token_ids: list[int] = Field(default_factory=list[int])
    output_token_ids: list[int] = Field(default_factory=list[int])
    output_logprobs: list[float] = Field(default_factory=list[float])


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    cost_usd: float | None = None


class AgentStep(Step):
    source: Literal["agent"] = "agent"

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])
    finish_reason: FinishReason | None = None
    refusal: str | None = None

    model: str | None = None
    usage: Usage | None = None
    sample: Sample | None = None
    raw: JsonValue = None


class ToolStep(Step):
    source: Literal["tool"] = "tool"

    call: ToolCall
    result: ToolResult | None = None
    actions: list[Action] | None = None
    raw: JsonValue = None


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


class LLMConfig(AgentConfig, extra="forbid"):
    """The settings every agent that calls a language model has."""

    model_name: str | None = None
    model: str | None = None
    gateway: bool = False
    system_prompt: SystemPrompt | None = None

    @field_validator("system_prompt", mode="before")
    @classmethod
    def _empty_text_is_no_prompt(cls, value: object) -> object:
        return None if value == "" else value

    def with_overrides(self, override: AgentConfig) -> Self:
        """These settings with ``override``'s on top; a prompt that adds goes after this one."""
        config = super().with_overrides(override)
        own = self.system_prompt
        added = config.system_prompt if "system_prompt" in override.model_fields_set else None
        if own is None or (added is not None and added.replace):
            return config
        if added is not None:
            own = own.model_copy(update={"text": f"{own.text}\n\n{added.text}"})
        return config.model_copy(update={"system_prompt": own})


class CLIConfig(LLMConfig):
    """The settings of every agent that runs a CLI; ``env`` adds variables to the CLI's own."""

    reasoning_effort: ReasoningEffort | None = None
    env: dict[ShellVariableName, str] = Field(default_factory=dict)


class ClaudeCLIConfig(CLIConfig):
    """Claude Code settings."""

    model_name: str = "Claude CLI"
    model: str = "claude-haiku-5-5"
    permission_mode: str = "bypassPermissions"
    reasoning_effort: ClaudeEffort | None = None
    screenshot_encoding: ScreenshotEncoding = ScreenshotEncoding()
    allowed_tools: list[str] = Field(
        default_factory=lambda: [
            "Read",
            "Write",
            "Edit",
            "Bash",
            "Glob",
            "Grep",
            "WebSearch",
            "WebFetch",
        ],
    )
    disallowed_tools: list[str] = Field(default_factory=list)


class CodexCLIConfig(CLIConfig):
    """Codex CLI settings; ``sandbox`` does not apply under an inference connection."""

    model_name: str = "Codex CLI"
    model: str = "gpt-6-luna"
    sandbox: Literal["read-only", "workspace-write", "danger-full-access"] = "workspace-write"


class PiConfig(CLIConfig):
    """Pi's config: ``model`` over Chat Completions, via the HUD gateway or ``OPENAI_BASE_URL``."""

    model_name: str = "Pi"
    model: str = "deepseek/deepseek-v4.1-flash"
    completion_kwargs: dict[str, Any] = Field(default_factory=dict)
    checkpoint: str | None = None
    model_info: dict[str, Any] = Field(default_factory=dict)
    extensions: dict[PiExtensionFile, str] = Field(default_factory=dict)
    screenshot_encoding: ScreenshotEncoding = ScreenshotEncoding(mime_type="image/png")

    @model_validator(mode="after")
    def _check_token_ids(self) -> Self:
        if "return_token_ids" in self.request_body:
            raise ValueError("pi does not record token ids or logprobs")
        return self

    @property
    def request_body(self) -> dict[str, Any]:
        body = {key: value for key, value in self.completion_kwargs.items() if key != "extra_body"}
        body.update(self.completion_kwargs.get("extra_body") or {})
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.checkpoint is not None:
            body["checkpoint"] = self.checkpoint
        return body


class NoopConfig(LLMConfig):
    """Settings of the agent that does nothing; it takes any task's and uses none."""

    def with_overrides(self, override: AgentConfig) -> Self:
        """These settings unchanged, whatever ``override`` sets."""
        return self
