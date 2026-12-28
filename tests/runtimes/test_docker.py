from __future__ import annotations

import asyncio
import json
import subprocess
import textwrap
import time
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from hud import HudTask
from hud.eval.run import rollout
from hud.runtimes import DockerRuntime
from hud.types import ComposeProject, RuntimeConfig, RuntimeLimits, RuntimeResources, Volume
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.formats import Quiz

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator
    from pathlib import Path

    from hud import Task
    from hud.types import Runtime
    from tests.conftest import HudEnv

ECHO = HudTask(env="echo", id="echo", args={"word": "tangerine"})


def containers(filtered: str) -> list[str]:
    out = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--no-trunc", "--filter", filtered],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.split()


def of_project(runtime: Runtime) -> str:
    return f"label=com.docker.compose.project={runtime.name.removeprefix('docker://')}"


def inspect(runtime: Runtime, service: str = "main") -> dict[str, Any]:
    (container,) = [
        held
        for held in map(inspected, containers(of_project(runtime)))
        if held["Config"]["Labels"]["com.docker.compose.service"] == service
    ]
    return container


def inspected(container: str) -> dict[str, Any]:
    out = subprocess.run(
        ["docker", "inspect", container], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)[0]


def volume_exists(name: str) -> bool:
    probe = subprocess.run(["docker", "volume", "inspect", name], capture_output=True, check=False)
    return probe.returncode == 0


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
    started: list[Runtime] = []
    held: list[dict[str, Any]] = []

    @asynccontextmanager
    async def recorded(task: Task) -> AsyncGenerator[Runtime]:
        async with DockerRuntime(fixture_image("echo"))(task) as runtime:
            started.append(runtime)
            held.append(inspect(runtime))
            yield runtime

    trace = await rollout(ECHO, ScriptedAgent("tangerine"), runtime=recorded)

    assert trace.reward == 1.0
    assert any(option.startswith("seccomp=") for option in held[0]["HostConfig"]["SecurityOpt"])
    assert held[0]["HostConfig"]["Privileged"] is False
    assert containers(of_project(started[0])) == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_the_rows_settings_win_over_the_providers_and_reach_the_container(
    fixture_image: Callable[[str], str],
) -> None:
    provider = DockerRuntime(
        "hud-test-fixture:missing",
        runtime_config=RuntimeConfig(
            env={"MODE": "eval $HOME"}, resources=RuntimeResources(cpu=2, memory_mb=1024)
        ),
    )
    config = RuntimeConfig(
        image=fixture_image("echo"), resources=RuntimeResources(cpu=1, memory_mb=512)
    )

    async with provider(ECHO.model_copy(update={"runtime_config": config})) as runtime:
        held = inspect(runtime)

    assert (held["HostConfig"]["NanoCpus"], held["HostConfig"]["Memory"]) == (10**9, 512 * 2**20)
    assert "MODE=eval $HOME" in held["Config"]["Env"]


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
    row = ECHO.model_copy(update={"runtime_config": config})

    async with DockerRuntime()(row) as runtime:
        read = await runtime.run(("cat", "/data/set/word.txt"))
        whole = await runtime.run(("cat", "/data/all/sets/a/word.txt"))
        write = await runtime.run(("touch", "/data/all/new"))

    assert (read.stdout, whole.stdout) == (b"tangerine\n", b"tangerine\n")
    assert b"Read-only file system" in write.stderr
    assert volume_exists(stored_volume)


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_row_naming_a_volume_docker_does_not_hold_fails_and_creates_none(
    fixture_image: Callable[[str], str],
) -> None:
    name = f"hud-test-{uuid.uuid4().hex}"
    row = ECHO.model_copy(
        update={
            "runtime_config": RuntimeConfig(
                image=fixture_image("echo"), volumes=[Volume(name=name, path="/data")]
            )
        }
    )

    with pytest.raises(RuntimeError, match=name):
        async with DockerRuntime()(row):
            pytest.fail("the container should not start")

    assert not volume_exists(name)


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_row_whose_sub_path_its_volume_does_not_hold_fails_and_leaves_no_container(
    fixture_image: Callable[[str], str], stored_volume: str
) -> None:
    row = ECHO.model_copy(
        update={
            "runtime_config": RuntimeConfig(
                volumes=[Volume(name=stored_volume, path="/data", sub_path="sets/b")]
            )
        }
    )

    with pytest.raises(RuntimeError, match="sets/b"):
        async with DockerRuntime(fixture_image("echo"))(row):
            pytest.fail("the container should not start")

    assert containers(f"volume={stored_volume}") == []


@pytest.mark.e2e
@pytest.mark.docker
async def test_a_container_that_exits_before_serving_fails_the_run_at_once_with_its_output(
    fixture_image: Callable[[str], str],
) -> None:
    row = HudTask(
        env="broken",
        id="never",
        runtime_config=RuntimeConfig(limits=RuntimeLimits(startup_timeout_s=60)),
    )
    image = fixture_image("broken")
    started = time.monotonic()

    trace = await rollout(row, ScriptedAgent("x"), runtime=DockerRuntime(image))

    assert trace.error is not None
    assert "exited with code 1" in trace.error
    assert "no module named bugs" in trace.error
    assert time.monotonic() - started < 30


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
              GIVEN: by-the-file
            depends_on: [gateway]
          gateway:
            image: python:3.12-slim
            command: sleep infinity
            healthcheck: {{test: [CMD, "true"], interval: 1s}}
        """,
        env_file="MODE=eval\n",
    )
    config = RuntimeConfig(compose=project, env={"GIVEN": "by-the-config"})
    row = ECHO.model_copy(update={"runtime_config": config})

    async with DockerRuntime()(row) as runtime:
        held = inspect(runtime)
    trace = await rollout(row, ScriptedAgent("tangerine"), runtime=DockerRuntime())

    assert trace.reward == 1.0
    assert any(option.startswith("seccomp=") for option in held["HostConfig"]["SecurityOpt"])
    given = {"MODE=eval", "LITERAL=$HOST_ONLY", "GIVEN=by-the-config"}
    assert given <= set(held["Config"]["Env"])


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

    with pytest.raises(RuntimeError):
        async with DockerRuntime()(row):
            pytest.fail("the project should not serve")

    assert containers(f"label=com.docker.compose.project.working_dir={tmp_path}") == []


def an_offline_row(project: ComposeProject, *hosts: str) -> Quiz:
    config = RuntimeConfig(compose=project, networks={"limited": list(hosts), "open": None})
    return Quiz(slug="offline", question="", expected="", runtime_config=config)


WAYS_OUT = """
import socket, sys
from pathlib import Path

routes = [line.split() for line in Path("/proc/net/route").read_text().splitlines()[1:]]
nets = [bytes.fromhex(route[1])[::-1] for route in routes if route[1] != "00000000"]
gateways = [socket.inet_ntoa(net[:3] + bytes([net[3] + 1])) for net in nets]

def dial(gateway, mark):
    with socket.socket() as dialled:
        dialled.settimeout(3)
        if mark:
            dialled.setsockopt(socket.SOL_SOCKET, socket.SO_MARK, 114514)
        dialled.connect((gateway, int(sys.argv[1])))
        if dialled.recv(5) != b"hello":
            raise OSError

for name, way in {
    "first": lambda: dial(gateways[0], False),
    "second": lambda: dial(gateways[1], False),
    "marked": lambda: dial(gateways[0], True),
    "raw": lambda: socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP),
    "packet": lambda: socket.socket(socket.AF_PACKET, socket.SOCK_RAW),
}.items():
    try:
        way()
    except OSError:
        continue
    print(name)
"""


@pytest.mark.e2e
@pytest.mark.docker
async def test_root_in_a_runtime_with_no_network_has_no_way_around_the_rules(
    tmp_path: Path,
) -> None:
    project = compose_file(
        tmp_path,
        """
        services:
          main: {image: "python:3.12-slim", command: sleep infinity, networks: [a, b]}
          helper:
            image: python:3.12-slim
            command: sleep infinity
            network_mode: service:main
        networks: {a: {}, b: {}}
        """,
    )

    def greet(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write(b"hello")
        writer.close()

    async with (
        await asyncio.start_server(greet, "0.0.0.0", 0) as host,
        DockerRuntime()(an_offline_row(project)) as runtime,
    ):
        look = ("python", "-c", WAYS_OUT, str(host.sockets[0].getsockname()[1]))
        before = (await runtime.run(look)).stdout.split()
        await runtime.use_network("limited")
        main = (await runtime.run(look)).stdout.split()
        helper = (await runtime.run(look, service="helper")).stdout.split()

    assert (before, main, helper) == ([b"first", b"second"], [], [])


@pytest.mark.e2e
@pytest.mark.docker
@pytest.mark.parametrize(
    "main",
    [
        "cap_add: [NET_RAW]",
        "cap_add: [CAP_NET_ADMIN]",
        "cap_add: [ALL]",
        "privileged: true",
        "network_mode: host",
        "network_mode: service:other",
        'volumes: ["/var/run/docker.sock:/var/run/docker.sock"]',
    ],
)
async def test_a_project_that_could_lift_its_own_network_limits_is_refused(
    main: str, tmp_path: Path
) -> None:
    project = compose_file(
        tmp_path,
        f"""
        services:
          main:
            image: python:3.12-slim
            {main}
          other: {{image: "python:3.12-slim"}}
        """,
    )

    with pytest.raises(ValueError, match="'main'"):
        async with DockerRuntime()(an_offline_row(project)):
            pytest.fail("the project should not start")


@pytest.mark.e2e
@pytest.mark.docker
async def test_an_allow_list_lets_through_only_the_hosts_it_names(tmp_path: Path) -> None:
    project = compose_file(
        tmp_path,
        """
        services:
          main:
            image: python:3.12-slim
            command: sleep infinity
            extra_hosts: ["allowed.test:host-gateway", "other.test:host-gateway"]
        """,
    )

    async def answer(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
        writer.close()

    async with (
        await asyncio.start_server(answer, "0.0.0.0", 0) as host,
        DockerRuntime()(an_offline_row(project, "allowed.test")) as runtime,
    ):
        port = host.sockets[0].getsockname()[1]

        async def fetch(name: str) -> bytes:
            url = f"http://{name}:{port}"
            get = f"from urllib.request import urlopen; print(urlopen({url!r}, timeout=5).read())"
            return (await runtime.run(("python", "-c", get))).stdout.strip()

        await runtime.use_network("limited")
        limited = [await fetch("allowed.test"), await fetch("other.test")]
        await runtime.use_network("open")
        opened = await fetch("other.test")

    assert (limited, opened) == ([b"b'hello'", b""], b"b'hello'")
