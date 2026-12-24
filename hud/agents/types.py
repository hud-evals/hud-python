from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    StringConstraints,
    model_validator,
)

from hud.capabilities.rfb import ScreenshotEncoding
from hud.types.agent import AgentConfig
from hud.types.solution import ShellVariableName

ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]
CodexReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
PiExtensionFile = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+\.(ts|js)$")]


class LLMConfig(AgentConfig):
    """The settings every agent that calls a language model has."""

    model_name: str | None = None
    model: str | None = None
    gateway: bool = False


class ClaudeCLIConfig(LLMConfig):
    """Claude Code settings; ``env`` adds variables, such as model tiers, to the CLI."""

    system_prompt: str | None = None
    model_name: str = "Claude CLI"
    model: str = "claude-haiku-5-5"
    permission_mode: str = "bypassPermissions"
    reasoning_effort: ClaudeEffort | None = None
    env: dict[ShellVariableName, str] = Field(default_factory=dict)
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


class CodexCLIConfig(LLMConfig):
    """Codex CLI settings; ``sandbox`` does not apply under an inference connection."""

    model_name: str = "Codex CLI"
    model: str = "gpt-6-luna"
    sandbox: Literal["read-only", "workspace-write", "danger-full-access"] = "workspace-write"
    reasoning_effort: CodexReasoningEffort | None = None


class PiConfig(LLMConfig):
    """Pi's config: ``model`` over Chat Completions, via the HUD gateway or ``OPENAI_BASE_URL``."""

    model_name: str = "Pi"
    model: str = "deepseek/deepseek-v4.1-flash"
    system_prompt: str | None = None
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
        if self.checkpoint is not None:
            body["checkpoint"] = self.checkpoint
        return body


class NoopConfig(LLMConfig):
    """Settings of the agent that does nothing; it takes any task's and uses none."""

    def with_overrides(self, override: AgentConfig) -> Self:
        """These settings unchanged, whatever ``override`` sets."""
        return self
