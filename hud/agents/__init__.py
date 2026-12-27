"""Agent implementations."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from hud.agents.base import Agent
from hud.settings import settings
from hud.types import AgentType
from hud.utils.deprecation import warn_deprecated
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.gateway import resolve_gateway_model

if TYPE_CHECKING:
    from typing import TypeAlias

    from hud.agents.claude.agent import ClaudeAgent
    from hud.agents.claude.cli.agent import ClaudeCLIAgent
    from hud.agents.codex.agent import CodexCLIAgent
    from hud.agents.gemini.agent import GeminiAgent
    from hud.agents.openai.agent import OpenAIAgent
    from hud.agents.openai_compatible.agent import OpenAIChatAgent
    from hud.agents.oracle import OracleAgent
    from hud.agents.pi.agent import PiAgent

    GatewayAgent: TypeAlias = (
        ClaudeAgent
        | ClaudeCLIAgent
        | CodexCLIAgent
        | GeminiAgent
        | OpenAIAgent
        | OpenAIChatAgent
        | PiAgent
    )


def create_agent(model: str, **kwargs: Any) -> GatewayAgent:
    """Create an agent routed through the HUD gateway; requires ``HUD_API_KEY``.

    The agent stays serializable, so ``HostedRuntime`` can rebuild it remotely. For your own
    provider keys, instantiate the agent class directly.
    """
    warn_deprecated(
        "`create_agent`",
        "construct the agent, such as `ClaudeCLIAgent(ClaudeCLIConfig(gateway=True))`",
    )
    direct_credentials = [name for name in ("api_key", "base_url") if name in kwargs]
    if direct_credentials:
        names = ", ".join(direct_credentials)
        raise ValueError(
            f"create_agent routes through the HUD gateway and does not accept {names}; "
            "instantiate the provider agent directly for custom/BYOK credentials"
        )
    if not settings.api_key:
        raise HudAuthenticationError("HUD_API_KEY is required to create a gateway agent")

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
    "ClaudeAgent": "hud.agents.claude.agent",
    "ClaudeCLIAgent": "hud.agents.claude.cli.agent",
    "CodexCLIAgent": "hud.agents.codex.agent",
    "GeminiAgent": "hud.agents.gemini.agent",
    "NoopAgent": "hud.agents.noop",
    "OpenAIAgent": "hud.agents.openai.agent",
    "OpenAIChatAgent": "hud.agents.openai_compatible.agent",
    "OracleAgent": "hud.agents.oracle",
    "PiAgent": "hud.agents.pi.agent",
}

__all__ = [
    "Agent",
    "ClaudeAgent",
    "ClaudeCLIAgent",
    "CodexCLIAgent",
    "GeminiAgent",
    "NoopAgent",
    "OpenAIAgent",
    "OpenAIChatAgent",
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
