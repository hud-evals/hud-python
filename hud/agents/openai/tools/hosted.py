"""OpenAI hosted tools configured by the OpenAI harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from openai.types.responses import ToolParam

from hud.agents.tools.hosted import HostedTool


@dataclass(frozen=True, kw_only=True)
class OpenAIHostedTool(HostedTool[ToolParam]):
    """OpenAI-hosted tool configured by the OpenAI harness."""


@dataclass(frozen=True, kw_only=True)
class OpenAICodeInterpreterTool(OpenAIHostedTool):
    container: dict[str, Any]

    def to_params(self) -> ToolParam:
        return cast("ToolParam", {"type": "code_interpreter", "container": self.container})


@dataclass(frozen=True, kw_only=True)
class OpenAIVideoReadTool(OpenAIHostedTool):
    """OpenAI's server-side video reader, which the model calls on uploaded clips."""

    def to_params(self) -> ToolParam:
        return cast("ToolParam", {"type": "video_read", "execution": "server"})


@dataclass(frozen=True, kw_only=True)
class OpenAIToolSearchTool(OpenAIHostedTool):
    """OpenAI tool search for large tool sets.

    When the request carries more function tools than ``threshold``, the agent marks them
    ``defer_loading`` so the model finds them through search.
    """

    threshold: int = 10

    def to_params(self) -> ToolParam:
        return cast("ToolParam", {"type": "tool_search"})
