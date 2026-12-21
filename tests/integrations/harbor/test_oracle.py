from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from hud.agents import OracleAgent
from hud.agents.base import Agent
from hud.capabilities import SSHClient
from hud.integrations import harbor
from hud.runtime import DockerRuntime
from tests.integrations.harbor.cases import assemble_case

if TYPE_CHECKING:
    from hud import Run

FIXTURE = Path(__file__).parent / "oracle"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(sys.platform == "win32", reason="adapted images are Linux containers"),
]


@pytest.mark.parametrize(
    ("solution", "user", "reward", "error"),
    [
        pytest.param(True, None, 1.0, None, id="solve-sh-runs-with-its-solution-env"),
        pytest.param(True, "solver", 1.0, None, id="a-non-root-image-user-stages-the-solution"),
        pytest.param(False, None, 0.0, "task 'oracle' has no reference solution", id="no-solve-sh"),
    ],
)
async def test_the_oracle_runs_an_adapted_harbor_tasks_solve_sh(
    sdk_wheel: Path,
    tmp_path: Path,
    solution: bool,
    user: str | None,
    reward: float,
    error: str | None,
) -> None:
    task = tmp_path / "harbor" / "oracle"
    assemble_case(FIXTURE, task)
    if not solution:
        shutil.rmtree(task / "solution")
    if user is not None:
        run_as(task, user)
    adapted = harbor.adapt(task, hud_requirement=str(sdk_wheel))
    assert adapted.failures == ()

    job = await adapted.taskset.run(OracleAgent(), runtime=DockerRuntime())

    (trace,) = job.traces
    assert trace.reward == reward
    if error is None:
        assert trace.error is None
    else:
        assert error in (trace.error or "")


class SolutionProbe(Agent):
    """Answers whether ``/solution`` exists where the agent runs, as a model agent would see it."""

    async def __call__(self, run: Run) -> None:
        ssh = await run.client.open("ssh")
        assert isinstance(ssh, SSHClient)
        found = await ssh.run("test -e /solution", check=False)
        run.trace.content = "present" if found.exit_status == 0 else "absent"


async def test_an_agent_other_than_the_oracle_sees_no_solution_directory(
    sdk_wheel: Path, tmp_path: Path
) -> None:
    task = tmp_path / "harbor" / "oracle"
    assemble_case(FIXTURE, task)
    run_as(task, "solver")
    adapted = harbor.adapt(task, hud_requirement=str(sdk_wheel))
    assert adapted.failures == ()

    job = await adapted.taskset.run(SolutionProbe(), runtime=DockerRuntime())

    (trace,) = job.traces
    assert trace.error is None
    assert trace.content == "absent"


def run_as(task: Path, user: str) -> None:
    dockerfile = task / "environment" / "Dockerfile"
    dockerfile.write_text(
        dockerfile.read_text("utf-8")
        + f"RUN useradd --create-home {user} && chown {user} /workspace\nUSER {user}\n",
        "utf-8",
    )
