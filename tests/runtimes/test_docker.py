from __future__ import annotations

import json
import subprocess
import textwrap
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from hud import HudTask
from hud.eval.run import rollout
from hud.runtimes import DockerRuntime, Shared
from hud.types import ComposeProject, RuntimeConfig, RuntimeLimits, RuntimeResources, Volume
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.runtimes.conftest import Recorded

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from hud import Run
    from hud.types import Runtime
    from tests.conftest import HudEnv

ECHO = HudTask(env="echo", id="echo", args={"word": "tangerine"})


def inspect(container: str) -> dict[str, Any]:
    out = subprocess.run(
        ["docker", "inspect", container], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)[0]


def containers(wanted: str) -> list[str]:
    out = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", wanted],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.split()


class Inspects(ScriptedAgent):
    async def __call__(self, run: Run) -> None:
        self.held = inspect((run.trace.runtime or "").removeprefix("docker://"))
        await super().__call__(run)


def container_of(runtime: Runtime) -> str:
    return runtime.name.removeprefix("docker://")


def volume_exists(name: str) -> bool:
    probe = subprocess.run(["docker", "volume", "inspect", name], capture_output=True, check=False)
    return probe.returncode == 0


def run(*command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.fixture
def stored_volume(fixture_image: Callable[[str], str]) -> Generator[str]:
    name = f"hud-test-{uuid.uuid4().hex}"
    write = "mkdir -p /v/sets/a && echo tangerine > /v/sets/a/word.txt"
    mount = f"type=volume,source={name},target=/v"
    subprocess.run(
        ["docker", "run", "--rm", "--mount", mount, fixture_image("echo"), "sh", "-c", write],
        capture_output=True,
        check=True,
    )
    yield name
    subprocess.run(["docker", "volume", "rm", "--force", name], capture_output=True, check=True)


@pytest.mark.e2e
@pytest.mark.docker
async def test_an_image_row_runs_in_a_confined_container_that_is_removed_after(
    fixture_image: Callable[[str], str],
) -> None:
    agent = Inspects("tangerine")

    trace = await rollout(ECHO, agent, runtime=DockerRuntime(fixture_image("echo")))

    assert trace.reward == 1.0
    assert any(option.startswith("seccomp=") for option in agent.held["HostConfig"]["SecurityOpt"])
    assert agent.held["HostConfig"]["Privileged"] is False
    assert containers(f"id={agent.held['Id']}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_the_rows_settings_win_over_the_providers_and_reach_the_container(
    fixture_image: Callable[[str], str],
) -> None:
    provider = DockerRuntime(
        "hud-test-fixture:missing",
        runtime_config=RuntimeConfig(
            resources=RuntimeResources(cpu=2, memory_mb=1024), env={"MODE": "eval"}
        ),
    )
    config = RuntimeConfig(
        image=fixture_image("echo"), resources=RuntimeResources(cpu=1, memory_mb=512)
    )
    agent = Inspects("tangerine")

    trace = await rollout(
        ECHO.model_copy(update={"runtime_config": config}), agent, runtime=provider
    )

    limits = agent.held["HostConfig"]
    assert trace.reward == 1.0
    assert (limits["NanoCpus"], limits["Memory"]) == (10**9, 512 * 2**20)
    assert "MODE=eval" in agent.held["Config"]["Env"]


@pytest.mark.e2e
@pytest.mark.docker
@pytest.mark.parametrize("placement", ["image", "compose"])
async def test_a_rows_volumes_are_mounted_read_only_and_outlive_the_container(
    placement: str, fixture_image: Callable[[str], str], stored_volume: str, tmp_path: Path
) -> None:
    volumes = [
        Volume(name=stored_volume, path="/data/set", sub_path="sets/a"),
        Volume(name=stored_volume, path="/data/all"),
    ]
    if placement == "image":
        config = RuntimeConfig(image=fixture_image("echo"), volumes=volumes)
    else:
        project = compose_file(tmp_path, f"services: {{main: {{image: {fixture_image('echo')}}}}}")
        config = RuntimeConfig(compose=project, volumes=volumes)

    async with DockerRuntime()("echo", config) as runtime:
        read = run("docker", "exec", container_of(runtime), "cat", "/data/set/word.txt")
        whole = run("docker", "exec", container_of(runtime), "cat", "/data/all/sets/a/word.txt")
        write = run("docker", "exec", container_of(runtime), "touch", "/data/all/new")

    assert (read.stdout, whole.stdout) == ("tangerine\n", "tangerine\n")
    assert "Read-only file system" in write.stderr
    assert volume_exists(stored_volume)


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_row_naming_a_volume_docker_does_not_hold_fails_and_creates_none(
    fixture_image: Callable[[str], str],
) -> None:
    name = f"hud-test-{uuid.uuid4().hex}"
    config = RuntimeConfig(image=fixture_image("echo"), volumes=[Volume(name=name, path="/data")])

    with pytest.raises(RuntimeError, match="no such volume"):
        async with DockerRuntime()("echo", config):
            pytest.fail("the container should not start")

    assert not volume_exists(name)


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_row_whose_sub_path_its_volume_does_not_hold_fails_and_leaves_no_container(
    fixture_image: Callable[[str], str], stored_volume: str
) -> None:
    config = RuntimeConfig(volumes=[Volume(name=stored_volume, path="/data", sub_path="sets/b")])

    with pytest.raises(RuntimeError, match="sets/b"):
        async with DockerRuntime(fixture_image("echo"))("echo", config):
            pytest.fail("the container should not start")

    assert containers(f"volume={stored_volume}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_container_past_its_run_limit_is_removed_while_held(
    fixture_image: Callable[[str], str],
) -> None:
    config = RuntimeConfig(limits=RuntimeLimits(run_timeout_s=2))

    async with DockerRuntime(fixture_image("echo"))("echo", config) as runtime:
        await eventually(lambda: containers(f"id={container_of(runtime)}") == [])


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_container_that_exits_before_serving_fails_at_once_with_its_output(
    fixture_image: Callable[[str], str],
) -> None:
    provider = Recorded(
        DockerRuntime(
            fixture_image("broken"),
            runtime_config=RuntimeConfig(limits=RuntimeLimits(startup_timeout_s=60)),
        )
    )
    started = time.monotonic()

    trace = await rollout(HudTask(env="broken", id="x"), ScriptedAgent("x"), runtime=provider)

    assert "exited with code 1" in (trace.error or "")
    assert "no module named bugs" in (trace.error or "")
    assert time.monotonic() - started < 30
    (container,) = provider.ids
    assert containers(f"id={container}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_shared_container_that_died_fails_one_run_and_is_replaced_for_the_next(
    fixture_image: Callable[[str], str],
) -> None:
    provider = Recorded(DockerRuntime(fixture_image("echo")))

    async with Shared(provider, width=1) as pool:
        await rollout(ECHO, ScriptedAgent("tangerine"), runtime=pool)
        run("docker", "kill", *provider.ids)
        failed = await rollout(ECHO, ScriptedAgent("tangerine"), runtime=pool)
        trace = await rollout(ECHO, ScriptedAgent("tangerine"), runtime=pool)

    assert "exited with code 137" in (failed.error or "")
    assert (trace.reward, len(provider.ids)) == (1.0, 2)


@pytest.mark.e2e
@pytest.mark.docker
@pytest.mark.parametrize("placement", ["image", "compose"])
async def test_a_variables_value_reaches_the_container_and_stays_out_of_a_failed_runs_error(
    placement: str, fixture_image: Callable[[str], str], tmp_path: Path
) -> None:
    def config(image: str) -> RuntimeConfig:
        env = {"TOKEN": "tang$erine${"}
        if placement == "image":
            return RuntimeConfig(image=image, env=env)
        project = compose_file(tmp_path, f"services: {{main: {{image: {image}}}}}")
        return RuntimeConfig(compose=project, env=env)

    async with DockerRuntime()("echo", config(fixture_image("echo"))) as runtime:
        held = inspect(container_of(runtime))["Config"]["Env"]
    failed = await rollout(
        ECHO.model_copy(update={"runtime_config": config("hud-test-fixture:missing")}),
        ScriptedAgent("tangerine"),
        runtime=DockerRuntime(),
    )

    assert "TOKEN=tang$erine${" in held
    assert "hud-test-fixture:missing" in (failed.error or "")
    assert "erine" not in (failed.error or "")


def compose_file(tmp_path: Path, document: str, env_file: str = "") -> ComposeProject:
    (tmp_path / ".env").write_text(env_file)
    (tmp_path / "compose.yaml").write_text(textwrap.dedent(document))
    return ComposeProject(root=tmp_path)


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_compose_project_serves_main_confined_through_its_network_owner(
    fixture_image: Callable[[str], str], tmp_path: Path, hud_env: HudEnv
) -> None:
    hud_env.set(HOST_ONLY="from-the-host")
    project = compose_file(
        tmp_path,
        f"""
        services:
          main:
            image: {fixture_image("echo")}
            network_mode: service:gateway
            environment:
              MODE: ${{MODE}}
              LITERAL: $$HOST_ONLY
            depends_on: [gateway]
          gateway:
            image: python:3.12-slim
            command: sleep infinity
            healthcheck: {{test: [CMD, "true"], interval: 1s}}
        """,
        env_file="MODE=eval\n",
    )

    row = ECHO.model_copy(update={"runtime_config": RuntimeConfig(compose=project)})
    agent = Inspects("tangerine")

    trace = await rollout(row, agent, runtime=DockerRuntime())

    held = agent.held
    compose = held["Config"]["Labels"]["com.docker.compose.project"]
    assert trace.reward == 1.0
    assert any(option.startswith("seccomp=") for option in held["HostConfig"]["SecurityOpt"])
    assert {"MODE=eval", "LITERAL=$HOST_ONLY"} <= set(held["Config"]["Env"])
    assert containers(f"label=com.docker.compose.project={compose}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_compose_project_whose_network_owner_dies_is_taken_down(
    fixture_image: Callable[[str], str], tmp_path: Path
) -> None:
    project = compose_file(
        tmp_path,
        f"""
        services:
          main:
            image: {fixture_image("echo")}
            network_mode: service:gateway
          gateway:
            image: python:3.12-slim
            command: python -c "print('gateway gave up'); raise SystemExit(1)"
        """,
    )

    row = ECHO.model_copy(update={"runtime_config": RuntimeConfig(compose=project)})
    trace = await rollout(row, ScriptedAgent("tangerine"), runtime=DockerRuntime())

    assert (trace.status, trace.grade) == ("error", None)
    assert containers(f"label=com.docker.compose.project.working_dir={tmp_path}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_compose_project_whose_main_exits_before_serving_fails_at_once_with_its_output(
    fixture_image: Callable[[str], str], tmp_path: Path
) -> None:
    project = compose_file(
        tmp_path,
        f"""
        services:
          main:
            image: {fixture_image("broken")}
        """,
    )
    config = RuntimeConfig(compose=project, limits=RuntimeLimits(startup_timeout_s=60))
    row = HudTask(env="broken", id="x", runtime_config=config)
    started = time.monotonic()

    trace = await rollout(row, ScriptedAgent("x"), runtime=DockerRuntime())

    assert "exited with code 1" in (trace.error or "")
    assert "no module named bugs" in (trace.error or "")
    assert time.monotonic() - started < 30
    assert containers(f"label=com.docker.compose.project.working_dir={tmp_path}") == []
