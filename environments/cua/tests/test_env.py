"""The CUA environment, served the way HUD serves it and driven over its control channel.

Each test starts a fresh environment process, starts a task with the arguments a
task row carries, and grades an answer: what a rollout does, without an agent.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from hud import Task
from hud.environment import HudProtocolError
from hud.environment.client import connect
from hud.runtime import SubprocessRuntime
from hud.types import Trace

from env import cua_task

ENV_SOURCE = Path(__file__).resolve().parent.parent / "env.py"
PASS = {"name": "ok", "command": "true", "weight": 1.0}


@asynccontextmanager
async def served(row: Task):
    """A fresh environment process serving ``row``, and a client connected to it."""
    async with SubprocessRuntime(ENV_SOURCE)(row) as runtime, connect(runtime) as client:
        yield client


async def test_the_manifest_publishes_the_screen_and_a_prompt_box(desktop):
    row = cua_task(prompt="p", bash_checks=[PASS])
    async with served(row) as client, client.setup(row.id, row.args) as setup:
        (template,) = await client.list_tasks()
        screens = [cap.env_url for cap in setup.capabilities if cap.name == "screen"]

    assert screens == [f"rfb://127.0.0.1:{desktop}"]
    arguments = template["args"]
    assert arguments["properties"]["prompt"]["x-hud-hint"] == "prompt"
    assert arguments["required"] == ["prompt"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param({}, "at least one grader", id="no-graders"),
        pytest.param(
            {"bash_checks": [{"name": "no", "command": "false", "weight": -1.0}]},
            "nonnegative",
            id="negative-weight",
        ),
        pytest.param({"grading_criteria": ["Anything."]}, "HUD_API_KEY is required", id="judge-without-key"),
    ],
)
async def test_a_misconfigured_task_fails_before_the_agent_sees_a_prompt(arguments, message):
    row = cua_task(prompt="p", **arguments)
    async with served(row) as client:
        with pytest.raises(HudProtocolError) as failure:
            async with client.setup(row.id, row.args):
                pass

    assert message in failure.value.message


@pytest.mark.parametrize(
    ("arguments", "score", "weights"),
    [
        pytest.param({"bash_checks": [PASS]}, 1.0, {"ok": 1.0}, id="passing-check"),
        pytest.param({"bash_checks": [{"name": "no", "command": "false"}]}, 0.0, {"no": 1.0}, id="failing-check"),
        pytest.param(
            {
                "bash_checks": [
                    {"name": "alpha", "command": "true", "weight": 0.4},
                    {"name": "beta", "command": "false", "weight": 0.6},
                ]
            },
            0.4,
            {"alpha": 0.4, "beta": 0.6},
            id="weighted-checks",
        ),
        pytest.param(
            {
                "bash_checks": [{"name": "ok", "command": "true", "weight": 0.3}],
                "grading_criteria": ["Says hello."],
            },
            1.0,
            {"ok": 0.5, "llm_judge": 0.5},
            id="checks-and-judge-split-the-score",
        ),
    ],
)
async def test_the_grade_weighs_named_checks_and_the_judge(arguments, score, weights, monkeypatch, judge):
    monkeypatch.setenv("HUD_API_KEY", "runtime-key")
    row = cua_task(prompt="Say hello.", **arguments)
    async with served(row) as client:
        async with client.setup(row.id, row.args) as setup:
            (prompt,) = setup.prompt
        (grade,) = await client.grade(row.id, row.args, [Trace(content="hello")])

    assert prompt.content.text.endswith("Say hello.")
    assert grade.reward == pytest.approx(score)
    assert {sub.name: sub.weight for sub in grade.subscores or []} == pytest.approx(weights)
    assert {authorization for authorization, _ in judge.requests} <= {"Bearer runtime-key"}


async def test_a_desktop_serves_one_task():
    row = cua_task(prompt="first", bash_checks=[PASS])
    async with served(row) as client:
        async with client.setup(row.id, row.args):
            with pytest.raises(HudProtocolError) as failure:
                async with client.setup(row.id, {**row.args, "prompt": "second"}):
                    pass

    assert "one task per host" in failure.value.message
