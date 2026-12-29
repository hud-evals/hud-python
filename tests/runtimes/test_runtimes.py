from __future__ import annotations

import asyncio
import os
import socket
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from hud import Agent, HudTask, Taskset, rollout
from hud.environment import load_environment
from hud.runtimes import DockerRuntime, LocalRuntime, ModalRuntime, Shared, SubprocessRuntime
from hud.runtimes.modal import ModalEndpoint
from hud.types import RuntimeConfig
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.envs import source
from tests.runtimes.conftest import SESSION, SESSIONS, gone, host_on_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from hud import Run
    from hud.types import Provider, Runtime
    from tests.fixtures.services import FakeServices

CONTAINER = pytest.param("DockerRuntime", marks=[pytest.mark.e2e, pytest.mark.docker])
MODAL = pytest.param("ModalRuntime", marks=[pytest.mark.e2e, pytest.mark.modal])
EVERY_RUNTIME = [
    "LocalRuntime",
    "SubprocessRuntime",
    "Shared",
    "an-address",
    "hud",
    CONTAINER,
    MODAL,
]


def serves(url: str) -> bool:
    host, port = url.removeprefix("tcp://").rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=1).close()
    except OSError:
        return False
    return True


@asynccontextmanager
async def placed(
    runtime: str, row: HudTask, request: pytest.FixtureRequest, startup: int = 120
) -> AsyncGenerator[tuple[HudTask, Provider | None, Callable[[], Awaitable[bool]]]]:
    path = source(row.env)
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
            local = LocalRuntime(lambda _name: load_environment(path), ready_timeout=startup)
            yield row, local, nothing_left
        case "SubprocessRuntime":
            yield row, SubprocessRuntime(path, ready_timeout=startup), nothing_left
        case "Shared":
            local = LocalRuntime(lambda _name: load_environment(path), ready_timeout=startup)
            yield row, Shared(local, width=2), nothing_left
        case "an-address":
            async with SubprocessRuntime(path)(row.env, None) as served:

                async def still_serving() -> bool:
                    return serves(served.url)

                yield row.at(served.url), None, still_serving
        case "hud":
            services: FakeServices = request.getfixturevalue("services")
            request.getfixturevalue("hud_env").set(HUD_API_KEY="k")
            async with SubprocessRuntime(path)(row.env, None) as served:
                host_on_runtime(services, served.url)

                async def released() -> bool:
                    created = len(services.requests("runtime", "POST", SESSIONS))
                    deleted = len(services.requests("runtime", "DELETE", SESSION))
                    return created == deleted > 0

                yield row.at("hud"), None, released
        case "DockerRuntime":
            label = uuid.uuid4().hex
            image = request.getfixturevalue("fixture_image")(row.env)
            limits = RuntimeConfig.model_validate({"limits": {"startup_timeout_s": startup}})
            docker = DockerRuntime(
                image, run_args=["--label", f"hud-test={label}"], runtime_config=limits
            )

            async def removed() -> bool:
                process = await asyncio.create_subprocess_exec(
                    *("docker", "ps", "--all", "--quiet", "--filter", f"label=hud-test={label}"),
                    stdout=asyncio.subprocess.PIPE,
                )
                listed, _ = await process.communicate()
                return process.returncode == 0 and not listed

            yield row, docker, removed
        case "ModalRuntime":
            import modal

            request.getfixturevalue("modal_account")
            image = request.getfixturevalue("modal_image")(row.env)
            limits = RuntimeConfig.model_validate({"limits": {"startup_timeout_s": startup}})
            inner = ModalRuntime(image=image, workdir="/hud", runtime_config=limits)
            sandboxes = []

            @asynccontextmanager
            async def recorded(name: str, config: RuntimeConfig | None) -> AsyncGenerator[Runtime]:
                async with inner(name, config) as placed_runtime:
                    assert isinstance(placed_runtime, ModalEndpoint)
                    sandboxes.append(placed_runtime.sandbox.object_id)
                    yield placed_runtime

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
    assert (trace.error or "").startswith("[task] ")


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


@pytest.mark.parametrize("runtime", [CONTAINER, MODAL])
async def test_a_verifier_in_its_own_sandbox_grades_the_answer_and_both_are_removed(
    runtime: str, request: pytest.FixtureRequest
) -> None:
    row = HudTask.model_validate(
        {
            "env": "echo",
            "id": "echo",
            "args": {"word": "plum"},
            "verifier": {
                "env": "echo",
                "id": "echo",
                "args": {"word": "tangerine"},
                "runtime_config": {"limits": {"startup_timeout_s": 600}},
            },
        }
    )

    async with placed(runtime, row, request) as (row, provider, nothing_left):
        trace = await rollout(row, ScriptedAgent("tangerine"), runtime=provider)
        await eventually(nothing_left)

    assert (trace.reward, trace.error) == (1.0, None)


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
