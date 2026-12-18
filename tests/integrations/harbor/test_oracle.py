from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from hud.agents import OracleAgent
from hud.integrations import harbor
from hud.runtime import DockerRuntime
from tests.integrations.harbor.cases import assemble_case

FIXTURE = Path(__file__).parent / "oracle"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(sys.platform == "win32", reason="adapted images are Linux containers"),
]


@pytest.mark.parametrize(
    ("solution", "reward", "error"),
    [
        pytest.param(True, 1.0, None, id="solve-sh-runs-with-its-solution-env"),
        pytest.param(False, 0.0, "task 'oracle' has no reference solution", id="no-solve-sh"),
    ],
)
async def test_the_oracle_runs_an_adapted_harbor_tasks_solve_sh(
    sdk_wheel: Path, tmp_path: Path, solution: bool, reward: float, error: str | None
) -> None:
    task = tmp_path / "harbor" / "oracle"
    assemble_case(FIXTURE, task)
    if not solution:
        shutil.rmtree(task / "solution")
    adapted = harbor.adapt(task, hud_requirement=str(sdk_wheel))
    assert adapted.failures == ()

    job = await adapted.taskset.run(OracleAgent(), runtime=DockerRuntime())

    (trace,) = job.traces
    assert trace.reward == reward
    if error is None:
        assert trace.error is None
    else:
        assert error in (trace.error or "")
