from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hud import Taskset, rollout
from hud.agents import AgentType
from hud.agents.types import LLMConfig, SystemPrompt
from hud.runtimes import LocalRuntime
from tests.fixtures.envs import source
from tests.fixtures.envs.workspace import env

if TYPE_CHECKING:
    from tests.conftest import HudEnv


EVERY_MODEL_AGENT = pytest.mark.parametrize(
    "kind", [AgentType.CLAUDE_CLI, AgentType.CODEX_CLI, AgentType.PI]
)


@pytest.mark.e2e
@pytest.mark.live
@EVERY_MODEL_AGENT
@pytest.mark.parametrize("replace", [False, True], ids=["adds", "replaces"])
async def test_every_agent_follows_the_system_prompt_its_row_sets(
    *, replace: bool, kind: AgentType, live: HudEnv
) -> None:
    (row,) = Taskset.from_file(source("workspace"))
    system = SystemPrompt(
        text="Do the task with your tools. End every reply with the word KUMQUAT.", replace=replace
    )
    briefed = row.model_copy(update={"agent_config": LLMConfig(system_prompt=system)})

    trace = await rollout(briefed, kind.cls(), runtime=LocalRuntime(env))

    assert (trace.reward, trace.error) == (1.0, None)
    assert "KUMQUAT" in (trace.content or ""), trace.content


@pytest.mark.e2e
@pytest.mark.live
@EVERY_MODEL_AGENT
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
