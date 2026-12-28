from __future__ import annotations

import asyncio
import os
import socket
from collections import Counter
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from hud import Agent, HudTask, Task, Taskset, rollout
from hud.environment import load_environment
from hud.runtimes import (
    DockerRuntime,
    LocalRuntime,
    ModalRuntime,
    Shared,
    SubprocessRuntime,
    ThisMachine,
)
from hud.types import ComposeProject, Provider, Runtime, RuntimeConfig, Volume
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.envs import source
from tests.fixtures.formats import Quiz
from tests.runtimes.conftest import SESSION, SESSIONS, gone, host_on_runtime
from tests.serving import serving

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable
    from pathlib import Path

    from hud import Run
    from hud.types import Provider
    from tests.fixtures.services import FakeServices

CONTAINER = pytest.param("DockerRuntime", marks=[pytest.mark.e2e, pytest.mark.docker])
MODAL = pytest.param("ModalRuntime", marks=[pytest.mark.e2e, pytest.mark.modal])
EVERY_RUNTIME = [
    "LocalRuntime",
    "SubprocessRuntime",
    "Shared",
    "address",
    "hud",
    CONTAINER,
    MODAL,
]


def serves(address: str) -> bool:
    host, port = address.removeprefix("tcp://").rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=1).close()
    except OSError:
        return False
    return True


@asynccontextmanager
async def placed(
    runtime: str, row: HudTask, request: pytest.FixtureRequest, startup: int = 120
) -> AsyncGenerator[tuple[HudTask, Provider | None, Callable[[], Awaitable[bool]]]]:
    fixture = row.env
    path = source(fixture)
    log = request.getfixturevalue("tmp_path") / "lifecycle.log"
    request.getfixturevalue("hud_env").set(HUD_FIXTURE_LIFECYCLE=str(log))

    async def nothing_left() -> bool:
        events = [
            line.split()[:2] for line in (log.read_text() if log.exists() else "").splitlines()
        ]
        here = str(os.getpid())
        started = Counter(pid for event, pid in events if event == "start")
        stopped = Counter(pid for event, pid in events if event == "stop")
        processes = {int(pid) for event, pid in events if event != "stop" and pid != here}
        return started[here] == stopped[here] and all(gone(pid) for pid in processes)

    match runtime:
        case "LocalRuntime":
            yield (
                row,
                LocalRuntime(lambda _task: load_environment(path), ready_timeout=startup),
                nothing_left,
            )
        case "SubprocessRuntime":
            yield row, SubprocessRuntime(path, ready_timeout=startup), nothing_left
        case "Shared":
            yield (
                row,
                Shared(
                    LocalRuntime(lambda _task: load_environment(path), ready_timeout=startup),
                    width=2,
                ),
                nothing_left,
            )
        case "address":
            async with serving(load_environment(path)) as address:

                async def still_serving() -> bool:
                    return serves(address)

                yield row.at(address), None, still_serving
        case "hud":
            services: FakeServices = request.getfixturevalue("services")
            request.getfixturevalue("hud_env").set(HUD_API_KEY="k")
            async with serving(load_environment(path)) as address:
                host_on_runtime(services, address)

                async def released() -> bool:
                    created = len(services.requests("runtime", "POST", SESSIONS))
                    deleted = len(services.requests("runtime", "DELETE", SESSION))
                    return created == deleted > 0

                yield row.at("hud"), None, released
        case "DockerRuntime":
            image = request.getfixturevalue("fixture_image")(fixture)
            limits = RuntimeConfig.model_validate({"limits": {"startup_timeout_s": startup}})
            inner = DockerRuntime(image, runtime_config=limits)
            projects: list[str] = []

            @asynccontextmanager
            async def recorded(task: Task) -> AsyncGenerator[Runtime]:
                async with inner(task) as started:
                    projects.append(started.name.removeprefix("docker://"))
                    yield started

            async def removed() -> bool:
                for project in projects:
                    label = f"label=com.docker.compose.project={project}"
                    for kind in ("container", "volume", "network"):
                        everything = ["--all"] if kind == "container" else []
                        listed = await ThisMachine().run(
                            ("docker", kind, "ls", "--quiet", *everything, "--filter", label)
                        )
                        if listed.returncode or listed.stdout:
                            return False
                return True

            yield row, recorded, removed
        case "ModalRuntime":
            import modal

            request.getfixturevalue("modal_account")
            image = request.getfixturevalue("modal_image")(fixture)
            limits = RuntimeConfig.model_validate({"limits": {"startup_timeout_s": startup}})
            inner = ModalRuntime(image, runtime_config=limits)
            sandboxes: list[str] = []

            @asynccontextmanager
            async def recorded(task: Task) -> AsyncGenerator[Runtime]:
                async with inner(task) as started:
                    sandboxes.append(started.name.removeprefix("modal://"))
                    yield started

            async def terminated() -> bool:
                for instance in sandboxes:
                    sandbox = modal.Sandbox.from_id(instance)
                    if await sandbox.poll.aio() is None:
                        return False
                return True

            yield row, recorded, terminated


LARGE = "x" * (4 * 1024 * 1024)


@pytest.mark.parametrize("runtime", EVERY_RUNTIME)
@pytest.mark.parametrize(
    ("fixture", "template", "word", "reward", "status"),
    [
        pytest.param("echo", "echo", "tangerine", 1.0, "completed", id="a-row-runs-to-its-grade"),
        pytest.param("echo", "echo", LARGE, 1.0, "completed", id="a-frame-of-megabytes-crosses"),
        pytest.param("faulty", "start_raises", None, None, "error", id="a-start-that-fails"),
    ],
)
async def test_a_runtime_places_the_env_carries_its_frames_and_leaves_nothing_behind(
    fixture: str,
    template: str,
    word: str | None,
    reward: float | None,
    status: str,
    runtime: str,
    request: pytest.FixtureRequest,
) -> None:
    row = HudTask(env=fixture, id=template, args={"word": word} if word else {})

    async with placed(runtime, row, request) as (row, provider, nothing_left):
        job = await Taskset(row.slug, [row]).run(ScriptedAgent(word or "x"), runtime=provider)
        await eventually(nothing_left)

    (trace,) = job.traces
    assert (trace.reward, trace.status) == (reward, status)


@pytest.mark.parametrize(
    "runtime", ["LocalRuntime", "SubprocessRuntime", "Shared", CONTAINER, MODAL]
)
@pytest.mark.parametrize(
    "fixture",
    ["broken", "stalls"],
    ids=["an-env-that-exits-at-once", "an-env-that-never-finishes-starting"],
)
async def test_an_env_that_cannot_serve_fails_the_run_before_the_prompt_and_is_cleaned_up(
    fixture: str, runtime: str, request: pytest.FixtureRequest
) -> None:
    row = HudTask(env=fixture, id="never")

    async with placed(runtime, row, request, startup=5) as (row, provider, nothing_left):
        job = await Taskset(row.slug, [row]).run(ScriptedAgent("x"), runtime=provider)
        await eventually(nothing_left)

    (trace,) = job.traces
    assert (trace.status, job.errors) == ("error", [trace])
    assert not any(step.source == "user" for step in trace.steps)
    assert trace.error is not None
    assert trace.error.startswith(("[provisioning] ", "[starting task] "))


@pytest.mark.parametrize("runtime", EVERY_RUNTIME)
async def test_cancelling_a_rollout_propagates_and_leaves_nothing_behind(
    runtime: str, request: pytest.FixtureRequest
) -> None:
    prompted = asyncio.Event()

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            prompted.set()
            await asyncio.sleep(3600)

    row = HudTask(env="echo", id="echo", args={"word": "tangerine"})

    async with placed(runtime, row, request) as (row, provider, nothing_left):
        pending = asyncio.create_task(Taskset(row.slug, [row]).run(Waits(), runtime=provider))
        await asyncio.wait_for(prompted.wait(), timeout=90)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        await eventually(nothing_left, within=10)


@asynccontextmanager
async def beside_this_machine(runtime: str, folder: Path) -> AsyncGenerator[tuple[Runtime, str]]:
    if runtime == "ThisMachine":
        yield ThisMachine(), "127.0.0.1"
        return
    (folder / "compose.yaml").write_text(
        "services: {main: {image: python:3.12-slim, command: sleep infinity, "
        "extra_hosts: ['model.test:host-gateway']}}"
    )
    config = RuntimeConfig(compose=ComposeProject(root=folder), networks={"closed": []})
    row = Quiz(slug="offline", question="", expected="", runtime_config=config)
    async with DockerRuntime()(row) as started:
        await started.use_network("closed")
        yield started, "model.test"


@pytest.mark.parametrize("runtime", ["ThisMachine", CONTAINER])
async def test_a_relay_adds_a_key_that_the_runtime_never_holds(
    runtime: str, tmp_path: Path
) -> None:
    sent: list[bytes] = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sent.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
        writer.close()

    async with (
        await asyncio.start_server(answer, "0.0.0.0", 0) as model,
        beside_this_machine(runtime, tmp_path) as (machine, host),
    ):
        url = f"http://{host}:{model.sockets[0].getsockname()[1]}/v1"
        async with machine.relay(url, {"x-api-key": "sekret"}) as address:
            get = f"from urllib.request import urlopen; print(urlopen({address!r}).read())"
            answered = await machine.run(("python3", "-c", get))
            seen = "/proc/self" if runtime == "ThisMachine" else "/proc/[0-9]*"
            look = f"cat {seen}/environ {seen}/cmdline | grep -c 'sek[r]et'"
            held = await machine.run(("sh", "-c", look))

    assert answered.stdout.strip() == b"b'hello'"
    assert b"x-api-key: sekret" in sent[0].lower()
    assert held.stdout.strip() == b"0"


async def test_a_row_served_at_an_address_refuses_volumes() -> None:
    row = HudTask(
        env="echo",
        id="echo",
        runtime_config=RuntimeConfig(
            volumes=[Volume(name="datasets", path="/data/set", sub_path="sets/a")],
        ),
    )

    trace = await rollout(row.at("hud"), ScriptedAgent("x"))

    assert trace.error is not None
    assert "volumes" in trace.error


@pytest.mark.parametrize(
    "volumes",
    [
        [{"name": "a", "path": "/data"}, {"name": "b", "path": "/data/b"}],
        [{"name": "a", "path": "/data"}, {"name": "b", "path": "/data/"}],
        [{"name": "../other", "path": "/data"}],
        [{"name": "a", "path": "data"}],
        [{"name": "a", "path": "/"}],
        [{"name": "a", "path": "/data,readonly=false"}],
        [{"name": "a", "path": "/data", "sub_path": "../other"}],
        [{"name": "a", "path": "/data", "sub_path": "/sets/a"}],
        [{"name": "a", "path": "/data", "sub_path": "sets/a,readonly=false"}],
        [{"name": "a", "path": "/data", "mode": "overlay"}],
        [{"name": "a", "path": f"/data/{n}"} for n in range(9)],
        [],
    ],
    ids=[
        "nested",
        "same-path",
        "name-climbs",
        "relative-path",
        "root",
        "path-comma",
        "sub-path-climbs",
        "absolute-sub-path",
        "sub-path-comma",
        "writable-mode",
        "nine-volumes",
        "empty",
    ],
)
def test_runtime_config_rejects_volumes_that_cannot_be_mounted(
    volumes: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValidationError):
        RuntimeConfig.model_validate({"volumes": volumes})
