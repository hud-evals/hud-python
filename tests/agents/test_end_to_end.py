from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hud import Taskset
from hud.agents import AgentType
from hud.runtimes import LocalRuntime
from tests.fixtures.envs import source
from tests.fixtures.envs.workspace import env

if TYPE_CHECKING:
    from tests.conftest import HudEnv


@pytest.mark.e2e
@pytest.mark.live
@pytest.mark.parametrize("kind", [AgentType.CLAUDE_CLI, AgentType.CODEX_CLI, AgentType.PI])
async def test_a_real_model_takes_the_workspace_fixture_to_its_reward(
    kind: AgentType, live: HudEnv
) -> None:
    path = source("workspace")
    agent = kind.cls()

    job = await Taskset.from_file(path).run(agent, runtime=LocalRuntime(env))

    (trace,) = job.traces
    assert (trace.reward, trace.error) == (1.0, None), (
        f"answered {trace.content!r}, ended {trace.status!r}"
    )
