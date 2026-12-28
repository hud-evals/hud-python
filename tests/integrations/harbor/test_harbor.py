from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from hud import Agent, Taskset
from hud.capabilities import SSH
from hud.integrations import harbor
from hud.runtimes import DockerRuntime
from tests.integrations.harbor.cases import assemble_case, build_images, read_expected

if TYPE_CHECKING:
    from hud import Run, Trace
    from hud.types import SubScore
    from tests.conftest import HudEnv

TASKS = Path(__file__).parent / "tasks"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(sys.platform == "win32", reason="the images are Linux containers"),
]


def cases() -> list[Any]:
    found = []
    for root in sorted(path for path in TASKS.iterdir() if path.is_dir()):
        spec = read_expected(root)
        for variant in spec.pop("case", [{}]):
            name = f"{root.name}[{variant['name']}]" if variant else root.name
            found.append(pytest.param(root, spec | variant, id=name))
    return found


class Solves(Agent):
    def __init__(self, script: str) -> None:
        super().__init__()
        self.script = script

    async def __call__(self, run: Run, shell: SSH) -> None:
        async with shell.open() as ssh:
            done = await ssh.run(self.script, check=False)
        if done.exit_status != 0:
            raise RuntimeError(f"the solution exited with {done.exit_status}: {done.stderr}")
        run.trace.content = str(done.stdout)


def scores(nodes: list[SubScore] | None, path: str = "") -> dict[str, float]:
    found = {}
    for node in nodes or []:
        found[path + node.name] = node.value
        found |= scores(node.children, f"{path}{node.name}/")
    return found


def report(trace: Trace) -> str:
    return f"{trace.error or ''}\n{(trace.grade.content if trace.grade else None) or ''}"


@pytest.mark.parametrize(("root", "expected"), cases())
async def test_a_harbor_task_grades_as_its_fixture_expects(
    root: Path, expected: dict[str, Any], tmp_path: Path, hud_env: HudEnv
) -> None:
    folder = tmp_path / root.name
    assemble_case(root, folder)
    hud_env.set(**expected.get("env", {}))
    row = harbor.load(folder, build_images(folder))
    agent = Solves((folder / "solution" / "solve.sh").read_text("utf-8"))

    job = await Taskset(row.slug, [row]).run(
        agent, runtime=DockerRuntime(), group=expected.get("group"), max_concurrent=1
    )

    assert len(job.traces) == expected.get("group", 1)
    for trace in job.traces:
        reward = expected.get("reward", 1.0) if expected.get("graded", True) else None
        assert trace.reward == reward, report(trace)
        assert expected.get("error", "") in report(trace)
        if "scores" in expected:
            assert trace.grade is not None
            assert scores(trace.grade.subscores) == expected["scores"], report(trace)


def test_a_folder_whose_image_nobody_built_is_refused_with_the_command_that_builds_it(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "Say Hello"
    assemble_case(TASKS / "agent-answer", folder)

    with pytest.raises(ValueError, match="docker build --tag harbor-say-hello-environment '"):
        harbor.load(folder, {})
