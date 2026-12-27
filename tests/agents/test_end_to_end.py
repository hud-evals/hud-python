from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

import pytest
from fastmcp import FastMCP

from hud import Taskset, rollout
from hud.agents import AgentType
from hud.agents.types import LLMConfig, SystemPrompt
from hud.environment.egress import Peer
from hud.runtimes import LocalRuntime
from hud.types import AgentConfig
from tests.fixtures.asgi import mcp_server
from tests.fixtures.environments import workspace_task
from tests.fixtures.envs import source
from tests.fixtures.envs.workspace import env

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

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


@pytest.mark.e2e
@pytest.mark.live
@EVERY_MODEL_AGENT
async def test_every_agent_calls_a_tool_on_the_environments_mcp_server(
    kind: AgentType, live: HudEnv, tmp_path: Path
) -> None:
    word = secrets.token_hex(4)
    server = FastMCP("words")

    @server.tool
    def read_word() -> str:
        return word

    async with mcp_server(server, name="words") as words:
        reachable = Peer("words", words.address[1])
        task = workspace_task(tmp_path, capabilities=(words,), peers=(reachable,))
        asked = task(prompt="Call the read_word tool, then reply with the word it returned.")
        trace = await rollout(asked, kind.cls(), runtime=LocalRuntime(task.env))

    assert trace.error is None
    assert word in (trace.content or "")


@pytest.mark.e2e
@pytest.mark.live
@pytest.mark.parametrize(
    ("kind", "cli_settings"),
    [
        (AgentType.CLAUDE_CLI, {"env": {"FLAVOR": "mint"}}),
        (AgentType.CODEX_CLI, {"shell_environment_policy": {"set": {"FLAVOR": "mint"}}}),
        (AgentType.PI, {"shellCommandPrefix": "export FLAVOR=mint"}),
    ],
)
async def test_every_cli_takes_its_own_settings(
    kind: AgentType, cli_settings: dict[str, JsonValue], live: HudEnv, tmp_path: Path
) -> None:
    task = workspace_task(tmp_path)
    asked = task(prompt="Run `echo $FLAVOR` in the shell, then reply with what it printed.")
    row = asked.model_copy(
        update={"agent_config": AgentConfig.model_validate({"cli_settings": cli_settings})}
    )

    trace = await rollout(row, kind.cls(), runtime=LocalRuntime(task.env))

    assert trace.error is None
    assert "mint" in (trace.content or ""), trace.content
