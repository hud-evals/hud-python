"""Every agent family takes each fixture environment to its reward on a real model through
the HUD gateway. A reward of 1 proves the prompt reached the model, its tool calls reached
the environment, and the grade came from the right task.

The families are the ``AgentType`` members that call a model; a fixture is any module in
``tests/fixtures/envs`` that declares the ``tasks`` it runs. Each family runs its default
model, so this lane is what proves the defaults work.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

from hud import Taskset
from hud.agents.types import PiConfig
from hud.runtime import LocalRuntime
from hud.types import AgentType
from tests.fixtures.envs import HERE, source

if TYPE_CHECKING:
    from tests.conftest import HudEnv

FIXTURES = sorted(
    path.stem
    for path in HERE.glob("*.py")
    if any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "tasks" for target in node.targets)
        for node in ast.parse(path.read_text()).body
    )
)

WITHOUT_SCREEN_SUPPORT = (AgentType.CODEX_CLI, AgentType.OPENAI_COMPATIBLE)
PI_READS_IMAGES = PiConfig(model_info={"input": ["text", "image"]})

# The HUD gateway does not serve Gemini's native API for now; drop this skip once it does.
GATEWAY_DOWN = pytest.mark.skip(reason="the HUD gateway does not serve Gemini's native API")

CELLS = [
    pytest.param(
        kind,
        fixture,
        id=f"{kind}-{fixture}",
        marks=GATEWAY_DOWN if kind is AgentType.GEMINI else (),
    )
    for kind in AgentType
    if kind.calls_model
    for fixture in (["screen", "workspace"] if kind.is_cli else FIXTURES)
    if fixture != "screen" or kind not in WITHOUT_SCREEN_SUPPORT
]


@pytest.mark.e2e
@pytest.mark.live
@pytest.mark.parametrize(("kind", "fixture"), CELLS)
async def test_a_real_model_takes_each_fixture_to_its_reward(
    kind: AgentType, fixture: str, live: HudEnv
) -> None:
    path = source(fixture)
    agent = kind.cls(PI_READS_IMAGES if kind is AgentType.PI else None)

    job = await Taskset.from_file(path).run(agent, runtime=LocalRuntime(path))

    (trace,) = job.traces
    assert (trace.reward, trace.error) == (1.0, None), (
        f"answered {trace.content!r}, stopped {trace.stop_reason!r}"
    )
