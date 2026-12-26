from __future__ import annotations

from typing import TYPE_CHECKING

from hud.types.agent import Agent

if TYPE_CHECKING:
    from hud.types.agent import Run


class NoneAgent(Agent):
    """Takes no steps and submits no answer."""

    async def __call__(self, run: Run) -> None:
        return None
