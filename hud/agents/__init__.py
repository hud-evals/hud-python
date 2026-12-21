from __future__ import annotations

from enum import StrEnum
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from hud.agents.base import Agent
from hud.agents.types import AgentConfig, ClaudeCLIConfig, CodexCLIConfig, NoopConfig, PiConfig
from hud.utils.gateway import resolve_gateway_model
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from typing import TypeAlias

    from hud.agents.claude.cli.agent import ClaudeCLIAgent
    from hud.agents.codex.agent import CodexCLIAgent
    from hud.agents.pi.agent import PiAgent

    GatewayAgent: TypeAlias = ClaudeCLIAgent | CodexCLIAgent | PiAgent


class AgentType(StrEnum):
    CLAUDE = "claude"
    CLAUDE_CLI = "claude_cli"
    CODEX_CLI = "codex_cli"
    OPENAI = "openai"
    GEMINI = "gemini"
    OPENAI_COMPATIBLE = "openai_compatible"
    PI = "pi"
    NOOP = "noop"

    @property
    def calls_model(self) -> bool:
        """Whether the agent needs a model."""
        return self is not AgentType.NOOP

    @property
    def cls(self) -> type[Agent]:
        match self:
            case AgentType.CLAUDE | AgentType.CLAUDE_CLI:
                name = "ClaudeCLIAgent"
            case AgentType.OPENAI | AgentType.CODEX_CLI:
                name = "CodexCLIAgent"
            case AgentType.OPENAI_COMPATIBLE | AgentType.PI:
                name = "PiAgent"
            case AgentType.NOOP:
                name = "NoopAgent"
            case AgentType.GEMINI:
                raise ValueError(_NO_GEMINI_AGENT)
        return cast("type[Agent]", __getattr__(name))

    @property
    def config_cls(self) -> type[AgentConfig]:
        """The agent's config class, without importing the agent."""
        match self:
            case AgentType.CLAUDE | AgentType.CLAUDE_CLI:
                return ClaudeCLIConfig
            case AgentType.OPENAI | AgentType.CODEX_CLI:
                return CodexCLIConfig
            case AgentType.OPENAI_COMPATIBLE | AgentType.PI:
                return PiConfig
            case AgentType.NOOP:
                return NoopConfig
            case AgentType.GEMINI:
                raise ValueError(_NO_GEMINI_AGENT)

    @classmethod
    def of(cls, agent: object) -> AgentType | None:
        """The agent type ``agent`` is an instance of, or ``None``."""
        for agent_type in (cls.CLAUDE_CLI, cls.CODEX_CLI, cls.PI, cls.NOOP):
            if isinstance(agent, agent_type.cls):
                return agent_type
        return None


_NO_GEMINI_AGENT = (
    "agent type 'gemini' has no agent in this hud release; the Gemini CLI agent it will run "
    "is not available yet"
)


def create_agent(model: str, **kwargs: Any) -> GatewayAgent:
    """Create an agent routed through the HUD gateway; requires ``HUD_API_KEY``."""
    PlatformClient.from_settings().require_key()

    if model in {member.value for member in AgentType}:
        agent_type = AgentType(model)
        if not agent_type.calls_model:
            raise ValueError(
                f"agent type {model!r} calls no model, so it has no gateway route; "
                f"construct {agent_type.cls.__name__}() instead"
            )
    else:
        entry = resolve_gateway_model(model)
        agent_type = AgentType(entry.sdk_agent_type)
        kwargs.setdefault("model", entry.model_name)
    kwargs["gateway"] = True
    return cast("GatewayAgent", agent_type.cls.load(kwargs))


_LAZY_EXPORTS = {
    "ClaudeCLIAgent": "hud.agents.claude.cli.agent",
    "CodexCLIAgent": "hud.agents.codex.agent",
    "NoopAgent": "hud.agents.noop",
    "PiAgent": "hud.agents.pi.agent",
}

__all__ = [
    "Agent",
    "AgentType",
    "ClaudeCLIAgent",
    "CodexCLIAgent",
    "NoopAgent",
    "PiAgent",
    "create_agent",
]


def __getattr__(name: str) -> object:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'hud.agents' has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
