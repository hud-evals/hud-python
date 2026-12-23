from __future__ import annotations

from typing import TYPE_CHECKING

from hud.agents.base import Agent
from hud.agents.types import NoopConfig

if TYPE_CHECKING:
    from hud.types.trace import Run


class NoopAgent(Agent[NoopConfig]):
    """Takes no steps and submits no answer."""

    config_cls = NoopConfig

    async def __call__(self, run: Run) -> None:
        return None
