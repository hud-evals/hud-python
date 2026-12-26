from __future__ import annotations

from enum import StrEnum
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from hud.agents.types import (
    ClaudeCLIConfig,
    CodexCLIConfig,
    PiConfig,
)
from hud.types.agent import AgentConfig
from hud.utils.gateway import resolve_gateway_model
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from hud.agents.claude.cli.agent import ClaudeCLIAgent
    from hud.agents.codex.agent import CodexCLIAgent
    from hud.agents.none import NoneAgent
    from hud.agents.oracle import OracleAgent
    from hud.agents.pi.agent import PiAgent
    from hud.types.agent import Agent


class AgentType(StrEnum):
    CLAUDE = "claude"
    CLAUDE_CLI = "claude_cli"
    CODEX_CLI = "codex_cli"
    OPENAI = "openai"
    GEMINI = "gemini"
    OPENAI_COMPATIBLE = "openai_compatible"
    PI = "pi"
    NONE = "none"
    ORACLE = "oracle"

    @property
    def calls_model(self) -> bool:
        """Whether the agent needs a model."""
        return self not in (AgentType.NONE, AgentType.ORACLE)

    @property
    def cls(self) -> type[Agent]:
        match self:
            case AgentType.CLAUDE | AgentType.CLAUDE_CLI:
                name = "ClaudeCLIAgent"
            case AgentType.OPENAI | AgentType.CODEX_CLI:
                name = "CodexCLIAgent"
            case AgentType.OPENAI_COMPATIBLE | AgentType.PI:
                name = "PiAgent"
            case AgentType.NONE:
                name = "NoneAgent"
            case AgentType.ORACLE:
                name = "OracleAgent"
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
            case AgentType.NONE | AgentType.ORACLE:
                return AgentConfig
            case AgentType.GEMINI:
                raise ValueError(_NO_GEMINI_AGENT)

    @classmethod
    def of(cls, agent: object) -> AgentType | None:
        """The agent type ``agent`` is an instance of, or ``None``."""
        for agent_type in (cls.CLAUDE_CLI, cls.CODEX_CLI, cls.PI, cls.NONE, cls.ORACLE):
            if isinstance(agent, agent_type.cls):
                return agent_type
        return None


_NO_GEMINI_AGENT = (
    "agent type 'gemini' has no agent in this hud release; the Gemini CLI agent it will run "
    "is not available yet"
)


def create_agent(model: str, **kwargs: Any) -> ClaudeCLIAgent | CodexCLIAgent | PiAgent:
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
    return cast("ClaudeCLIAgent | CodexCLIAgent | PiAgent", agent_type.cls.load(kwargs))


_LAZY_EXPORTS = {
    "ClaudeCLIAgent": "hud.agents.claude.cli.agent",
    "CodexCLIAgent": "hud.agents.codex.agent",
    "NoneAgent": "hud.agents.none",
    "OracleAgent": "hud.agents.oracle",
    "PiAgent": "hud.agents.pi.agent",
}

__all__ = [
    "AgentType",
    "ClaudeCLIAgent",
    "CodexCLIAgent",
    "NoneAgent",
    "OracleAgent",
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
