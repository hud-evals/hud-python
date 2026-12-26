from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastmcp import FastMCP

from hud import Environment, HudTask, Taskset, rollout
from hud.agents import OracleAgent
from hud.agents.types import LLMConfig, ToolStep
from hud.capabilities import Command, File, MCPCall
from hud.runtimes import LocalRuntime
from hud.types import Action, Solution
from tests.fixtures.asgi import mcp_server

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from hud.capabilities import MCP


@pytest.fixture
async def counter() -> AsyncGenerator[tuple[MCP, list[int]]]:
    server = FastMCP("counter")
    added: list[int] = []

    @server.tool
    def add(amount: int) -> None:
        added.append(amount)

    @server.tool
    def jam() -> None:
        raise ValueError("the counter jammed")

    async with mcp_server(server, name="counter") as capability:
        yield capability, added


def lab(root: Path, *capabilities: MCP) -> Environment:
    env = Environment("lab", capabilities=capabilities)
    env.workspace(root, guest_path=str(root))

    @env.template()
    async def solve():
        answer = yield "Solve it."
        log = root / "log.txt"
        yield 1.0 if answer == "5" and log.exists() and log.read_text() == "hi 7\n" else 0.0

    return env


async def test_the_oracle_puts_files_in_place_runs_each_action_and_submits_the_answer(
    counter: tuple[MCP, list[int]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_LEVEL", "7")
    capability, added = counter
    script = tmp_path / "bin" / "solve.sh"
    task = HudTask(
        env="lab",
        id="solve",
        agent_config=LLMConfig(model="any"),
        solution=Solution(
            actions=[
                Command(
                    files=[
                        File(
                            path=str(script),
                            content=b'#!/bin/sh\necho "hi $LEVEL"\n',
                            executable=True,
                        ),
                        File(path=str(tmp_path / "empty"), content=b""),
                        File(path=str(tmp_path / "raw"), content=b"\xff\x00\n"),
                    ],
                    command=f"cat; {script} > {tmp_path}/log.txt",
                    env={"LEVEL": "${LAB_LEVEL:-1}"},
                ),
                MCPCall(name="add", arguments={"amount": 2}),
                MCPCall(name="add", arguments={"amount": 3}),
            ],
            answer="5",
        ),
    )

    trace = await rollout(task, OracleAgent(), runtime=LocalRuntime(lab(tmp_path, capability)))

    assert (trace.status, trace.reward) == ("completed", 1.0), trace.error
    assert added == [2, 3]
    assert (tmp_path / "raw").read_bytes() == b"\xff\x00\n"
    assert (tmp_path / "empty").read_bytes() == b""
    assert [step.call.name for step in trace.steps if isinstance(step, ToolStep)] == [
        "ssh",
        "add",
        "add",
    ]


@pytest.mark.parametrize(
    ("failing", "output"),
    [
        (Command(command="echo gave up >&2; exit 3"), "gave up"),
        (MCPCall(name="jam"), "the counter jammed"),
    ],
    ids=["a-command", "a-tool"],
)
async def test_an_action_that_fails_ends_the_run_with_its_output_and_no_later_action(
    failing: Action, output: str, counter: tuple[MCP, list[int]], tmp_path: Path
) -> None:
    capability, added = counter
    solution = Solution(actions=[failing, MCPCall(name="add", arguments={"amount": 5})], answer="5")
    task = HudTask(env="lab", id="solve", solution=solution)

    trace = await rollout(task, OracleAgent(), runtime=LocalRuntime(lab(tmp_path, capability)))

    assert trace.status == "error"
    assert output in (trace.error or "")
    assert (added, trace.content) == ([], None)


async def test_a_file_the_agents_user_cannot_write_is_named(tmp_path: Path) -> None:
    (tmp_path / "taken").touch()
    path = str(tmp_path / "taken" / "solve.sh")
    solution = Solution(actions=[Command(files=[File(path=path, content=b"x")])])
    task = HudTask(env="lab", id="solve", solution=solution)

    trace = await rollout(task, OracleAgent(), runtime=LocalRuntime(lab(tmp_path)))

    assert trace.status == "error"
    assert path in (trace.error or "")


async def test_an_action_names_its_capability_where_there_are_several(tmp_path: Path) -> None:
    env = lab(tmp_path / "main")
    env.workspace(tmp_path / "spare", name="spare", guest_path=str(tmp_path / "spare"))
    write = f"echo hi 7 > {tmp_path}/main/log.txt"

    async def solved(action: Action) -> tuple[float | None, str | None]:
        solution = Solution(actions=[action], answer="5")
        task = HudTask(env="lab", id="solve", solution=solution)
        trace = await rollout(task, OracleAgent(), runtime=LocalRuntime(env))
        return trace.reward, trace.error

    reward, error = await solved(Command(command=write))
    assert reward is None
    assert "spare" in (error or "")
    assert await solved(Command(command=write, capability="shell")) == (1.0, None)


@pytest.mark.parametrize(
    "impossible",
    [MCPCall(name="add"), Command(command="ls", capability="spare")],
    ids=["no-such-protocol", "no-such-name"],
)
async def test_nothing_runs_when_the_environment_lacks_what_a_later_action_needs(
    impossible: Action, tmp_path: Path
) -> None:
    actions = [Command(command=f"touch {tmp_path}/ran"), impossible]
    task = HudTask(env="lab", id="solve", solution=Solution(actions=actions))

    trace = await rollout(task, OracleAgent(), runtime=LocalRuntime(lab(tmp_path)))

    assert (trace.status, trace.reward) == ("error", None)
    assert "solution action 2" in (trace.error or "")
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    ("solution", "problem"),
    [
        (None, "has none"),
        ({"actions": [{"protocol": "ssh", "comand": "ls"}]}, "comand"),
        ({"actions": [{"protocol": "rfb", "x": 1}]}, "rfb"),
    ],
    ids=["no-solution", "a-typo", "a-protocol-it-does-not-speak"],
)
async def test_a_solution_the_oracle_cannot_carry_out_is_refused_before_anything_is_placed(
    solution: dict[str, object] | None, problem: str
) -> None:
    started: list[str] = []
    env = Environment("lab")

    @env.initialize
    async def start() -> None:
        started.append("lab")

    solved = HudTask(env="lab", id="solve", slug="solved", solution=Solution(answer="5"))
    unsolved = HudTask.model_validate(
        {"env": "lab", "id": "solve", "slug": "unsolved", "solution": solution}
    )

    with pytest.raises(ValueError, match=problem) as refused:
        await Taskset("rows", [solved, unsolved]).run(OracleAgent(), runtime=LocalRuntime(env))

    assert "'unsolved'" in str(refused.value)
    assert started == []
