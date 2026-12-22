"""The oracle on an environment's own workspace whose sessions drop to an unprivileged user."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hud import Environment, Task
from hud.agents import OracleAgent
from hud.agents.base import Agent
from hud.capabilities import SSHClient
from hud.eval.solution import SOLUTION_ROOT
from hud.runtime import LocalRuntime, Runtime
from tests.conftest import SANDBOX

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run

pytestmark = [*SANDBOX]

SOLVE = {
    "kind": "solution",
    "steps": [
        {
            "kind": "ssh",
            "files": [
                {
                    "path": "solve.sh",
                    "content": "#!/bin/sh\necho 42 > /workspace/answer\n",
                    "executable": True,
                }
            ],
            "command": f"{SOLUTION_ROOT}/solve.sh",
        }
    ],
}


def answered(root: Path) -> Environment:
    env = Environment("answered")
    env.workspace(root, shell_uid=1000, require_isolation=True)

    @env.template()
    async def answer():
        answer_file = root / "answer"
        answer_file.unlink(missing_ok=True)
        yield "Write 42 to /workspace/answer."
        yield 1.0 if answer_file.is_file() and answer_file.read_text() == "42\n" else 0.0

    return env


class SolutionProbe(Agent):
    async def __call__(self, run: Run) -> None:
        shell = await run.client.open("shell")
        assert isinstance(shell, SSHClient)
        found = await shell.run(f"test -e {SOLUTION_ROOT}", check=False)
        run.trace.content = "present" if found.exit_status == 0 else "absent"


async def test_the_oracle_stages_its_solution_where_sessions_run_as_an_unprivileged_user(
    tmp_path: Path,
) -> None:
    env = answered(tmp_path / "root")
    task = Task(env=env.name, id="answer", validation=[SOLVE])

    job = await task.run(OracleAgent(), runtime=LocalRuntime(env))

    (trace,) = job.traces
    assert (trace.reward, trace.error) == (1.0, None)


@pytest.mark.parametrize("oracle_first", [True, False], ids=["after-an-oracle", "alone"])
async def test_an_agent_other_than_the_oracle_sees_no_solution_directory(
    tmp_path: Path, oracle_first: bool
) -> None:
    env = answered(tmp_path / "root")
    task = Task(env=env.name, id="answer", validation=[SOLVE])

    async with LocalRuntime(env)(task) as served:
        runtime = Runtime(served.url)
        if oracle_first:
            solved = await task.run(OracleAgent(), runtime=runtime)
            assert solved.traces[0].reward == 1.0
        probed = await task.run(SolutionProbe(), runtime=runtime)

    (trace,) = probed.traces
    assert (trace.error, trace.content) == (None, "absent")
