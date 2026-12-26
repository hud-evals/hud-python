from __future__ import annotations

from typing import TYPE_CHECKING

from hud.agents.types import NoSettings
from hud.types.agent import Agent

if TYPE_CHECKING:
    from hud.types.agent import Run


class NoneAgent(Agent[NoSettings]):
    """Takes no steps and submits no answer."""

    name = "none"

    async def __call__(self, run: Run) -> None:
        return None
