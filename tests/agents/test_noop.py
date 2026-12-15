from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hud.agents import create_agent

if TYPE_CHECKING:
    from tests.conftest import HudEnv


def test_create_agent_refuses_noop_since_it_has_no_gateway_route(hud_env: HudEnv) -> None:
    hud_env.set(HUD_API_KEY="sk-hud-test")

    with pytest.raises(ValueError, match="construct NoopAgent"):
        create_agent("noop")
