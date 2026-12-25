from __future__ import annotations

from typing import TYPE_CHECKING

from hud.agents.types import NoopConfig
from hud.types.agent import Agent

if TYPE_CHECKING:
    from hud.types.agent import Run


class NoopAgent(Agent[NoopConfig]):
    """Takes no steps and submits no answer."""

    async def __call__(self, run: Run) -> None:
        return None
