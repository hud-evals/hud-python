from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from .claude.cli.agent import ClaudeCLIAgent
from .codex.agent import CodexCLIAgent
from .none import NoneAgent
from .oracle import OracleAgent
from .pi.agent import PiAgent

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.types.agent import Agent

AGENTS: Final[Mapping[str, type[Agent[Any]]]] = {
    "claude": ClaudeCLIAgent,
    "codex": CodexCLIAgent,
    "pi": PiAgent,
    "none": NoneAgent,
    "oracle": OracleAgent,
}

__all__ = [
    "AGENTS",
    "ClaudeCLIAgent",
    "CodexCLIAgent",
    "NoneAgent",
    "OracleAgent",
    "PiAgent",
]
