from __future__ import annotations

import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from hud import Agent, rollout
from hud.capabilities import MCP, SSH
from hud.integrations import harbor
from hud.runtimes import DockerRuntime, Shared
from hud.types import RuntimeConfig, Volume
from tests.fixtures.agents import ScriptedAgent
from tests.integrations.harbor.cases import assemble_case, read_expected

if TYPE_CHECKING:
    from collections.abc import Generator

    from hud import Run, Trace
    from hud.types import Provider, SubScore

TASKS = Path(__file__).parent / "tasks"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(sys.platform == "win32", reason="adapted images are Linux containers"),
]


@dataclass(frozen=True)
class Case:
    fixture: str
    name: str
    reward: float | None
    scores: dict[str, float] | None
    error: str | None
    repeat: int
    group: int | None
    shared_width: int | None
    probe: dict[str, Any] | None
    env: dict[str, str]
    volumes: dict[str, str]
    startup_error: str | None

    @property
    def id(self) -> str:
        return f"{self.fixture}[{self.name}]" if self.name else self.fixture


def load_cases() -> list[Case]:
    cases = []
    fixtures = (path for path in TASKS.iterdir() if path.is_dir() and path.name != "__pycache__")
    for root in sorted(fixtures):
        spec = read_expected(root)
        spec.pop("base", None)
        for variant in spec.pop("case", None) or [{}]:
            merged = {**spec, **variant}
            runtime = {**spec.get("runtime", {}), **variant.get("runtime", {})}
            cases.append(
                Case(
                    fixture=root.name,
                    name=merged.get("name", ""),
                    reward=merged.get("reward", 1.0) if merged.get("graded", True) else None,
                    scores=merged.get("scores"),
                    error=merged.get("error"),
                    repeat=merged.get("repeat", 1),
                    group=merged.get("group"),
                    shared_width=merged.get("shared_width"),
                    probe=merged.get("capability_probe"),
                    env=runtime.get("env", {}),
                    volumes=runtime.get("volumes", {}),
                    startup_error=merged.get("startup_error"),
                )
            )
    return cases


CASES = load_cases()
RUNNABLE = [case for case in CASES if case.startup_error is None]
REFUSED = [case for case in CASES if case.startup_error is not None]


class Oracle(Agent):
    def __init__(self, solution: str, *, repeat: int, probe: str | None) -> None:
        super().__init__()
        self.solution = solution
        self.repeat = repeat
        self.probe = probe
        self.probed: list[list[str]] = []

    async def __call__(self, run: Run, shell: SSH, tools: list[MCP]) -> None:
        if self.probe is not None:
            probed = next(cap for cap in tools if cap.name == self.probe)
            async with probed.open() as mcp:
                self.probed.append(sorted(tool.name for tool in await mcp.list_tools()))
        stdout = ""
        async with shell.open() as ssh:
            for session in range(self.repeat):
                result = await ssh.run(self.solution, check=False)
                if result.exit_status != 0:
                    raise RuntimeError(
                        f"solution session {session} exited with {result.exit_status}:\n"
                        f"{result.stdout}\n{result.stderr}"
                    )
                stdout = str(result.stdout)
        run.trace.content = stdout


def adapted(case: Case, sdk_wheel: Path, tmp_path: Path) -> harbor.AdaptResult:
    dataset = tmp_path / "harbor-fixtures"
    assemble_case(TASKS / case.fixture, dataset / case.fixture, "managed")
    result = harbor.adapt(dataset, hud_requirement=str(sdk_wheel))
    assert result.failures == ()
    return result


@pytest.fixture
def docker(case: Case) -> Generator[DockerRuntime]:
    volumes = []
    for path, source in case.volumes.items():
        volume = Volume(name=f"hud-test-{uuid.uuid4().hex}", path=path)
        mount = f"type=volume,source={volume.name},target=/v"
        filled = subprocess.run(
            ["docker", "create", "--mount", mount, "python:3.12-slim"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        folder = TASKS / case.fixture / source
        subprocess.run(["docker", "cp", f"{folder}/.", f"{filled}:/v"], check=True)
        subprocess.run(["docker", "rm", filled], capture_output=True, check=True)
        volumes.append(volume)
    yield DockerRuntime(runtime_config=RuntimeConfig(env=case.env, volumes=volumes or None))
    for volume in volumes:
        subprocess.run(["docker", "volume", "rm", volume.name], capture_output=True, check=True)


def scores(nodes: list[SubScore] | None, path: str = "") -> dict[str, float]:
    found = {}
    for node in nodes or []:
        found[path + node.name] = node.value
        found |= scores(node.children, f"{path}{node.name}/")
    return found


def report(trace: Trace) -> str:
    content, info = (trace.grade.content, trace.grade.info) if trace.grade else (None, {})
    return "\n".join(
        str(part)
        for part in (
            trace.content,
            trace.error,
            content,
            info.get("stdout"),
            info.get("stderr"),
        )
        if part
    )


@pytest.mark.parametrize("case", RUNNABLE, ids=[case.id for case in RUNNABLE])
async def test_a_harbor_task_grades_as_its_fixture_expects(
    case: Case, docker: DockerRuntime, sdk_wheel: Path, tmp_path: Path
) -> None:
    taskset = adapted(case, sdk_wheel, tmp_path).taskset
    runtime: Provider = Shared(docker, width=case.shared_width) if case.shared_width else docker
    oracle = Oracle(
        (tmp_path / "harbor-fixtures" / case.fixture / "solution" / "solve.sh").read_text("utf-8"),
        repeat=case.repeat,
        probe=None if case.probe is None else case.probe["name"],
    )

    job = await taskset.run(oracle, runtime=runtime, group=case.group, max_concurrent=1)

    assert len(job.traces) == (case.group or 1)
    for trace in job.traces:
        detail = report(trace)
        assert trace.reward == case.reward, detail
        if case.error is not None:
            assert case.error in detail
        if case.scores is not None:
            assert trace.grade is not None
            assert scores(trace.grade.subscores) == case.scores, detail
    if case.probe is not None:
        assert oracle.probed == [sorted(case.probe["tools"])] * len(job.traces)


@pytest.mark.parametrize("case", REFUSED, ids=[case.id for case in REFUSED])
async def test_a_controller_with_an_unusable_configuration_refuses_to_serve(
    case: Case, docker: DockerRuntime, sdk_wheel: Path, tmp_path: Path
) -> None:
    (row,) = adapted(case, sdk_wheel, tmp_path).taskset

    trace = await rollout(row, ScriptedAgent("x"), runtime=docker)

    assert case.startup_error is not None
    assert case.startup_error in (trace.error or "")
