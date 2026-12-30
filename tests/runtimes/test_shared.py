from __future__ import annotations

import asyncio
import itertools
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from hud import Agent, Environment, HudTask, Taskset, rollout
from hud.runtimes import LocalRuntime, Shared
from hud.types import Runtime, RuntimeConfig, RuntimeLimits
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud import Run
    from hud.types.runtime import Streams


async def test_a_pool_boots_once_and_holds_at_most_width_rollouts_at_a_time() -> None:
    events = []
    env = Environment("sim")

    @env.initialize
    async def up() -> None:
        events.append("up")

    @env.template()
    async def step(n: int):
        yield "go"
        yield 1.0

    live = [0]
    seen = []

    class Overlaps(Agent):
        async def __call__(self, run: Run) -> None:
            live[0] += 1
            await eventually(lambda: live[0] >= 2)
            await asyncio.sleep(0.05)
            seen.append(live[0])
            live[0] -= 1

    pool = Shared(LocalRuntime(env), width=2)
    job = await Taskset("sim", [step(n=1), step(n=2)]).run(Overlaps(), runtime=pool, group=2)

    assert [trace.reward for trace in job.traces] == [1.0] * 4
    assert (events, max(seen)) == (["up"], 2)


async def test_an_open_pool_stays_warm_across_calls_and_stops_when_its_scope_closes() -> None:
    events = []
    env = Environment("sim")

    @env.initialize
    async def up() -> None:
        events.append("up")

    @env.shutdown
    async def down() -> None:
        events.append("down")

    @env.template()
    async def step():
        yield "go"
        yield 1.0

    async with Shared(LocalRuntime(env), width=2) as pool:
        await rollout(step(), ScriptedAgent("x"), runtime=pool)
        await rollout(step(), ScriptedAgent("x"), runtime=pool)
        assert events == ["up"]

    assert events == ["up", "down"]


async def test_each_environment_and_runtime_configuration_gets_its_own_host() -> None:
    placed = []

    def build(name: str) -> Environment:
        env = Environment(name)

        @env.template()
        async def step():
            yield "go"
            yield 1.0

        return env

    @asynccontextmanager
    async def sized(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        assert config is not None and config.resources is not None
        placed.append((name, config.resources.cpu))
        async with LocalRuntime(build)(name, None, **wanted) as runtime:
            yield runtime

    rows = [
        HudTask(env="sim", id="step", slug="small", runtime_config={"resources": {"cpu": 1}}),
        HudTask(env="sim", id="step", slug="small-again", runtime_config={"resources": {"cpu": 1}}),
        HudTask(env="sim", id="step", slug="large", runtime_config={"resources": {"cpu": 4}}),
        HudTask(env="lab", id="step", slug="other", runtime_config={"resources": {"cpu": 1}}),
    ]
    job = await Taskset("sim", rows).run(ScriptedAgent("x"), runtime=Shared(sized, width=4))

    assert job.reward == 1.0
    assert sorted(placed) == [("lab", 1), ("sim", 1), ("sim", 4)]


async def test_a_failed_boot_fails_its_own_lease_and_the_next_lease_boots_again() -> None:
    attempts = []
    env = Environment("sim")

    @env.template()
    async def step():
        yield "go"
        yield 1.0

    @asynccontextmanager
    async def flaky(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        attempts.append(name)
        if len(attempts) == 1:
            raise RuntimeError("boot failed")
        async with LocalRuntime(env)(name, config, **wanted) as runtime:
            yield runtime

    row = step()
    job = await Taskset(row.slug, [row]).run(
        ScriptedAgent("x"), runtime=Shared(flaky, width=1), group=2, max_concurrent=1
    )

    assert [(trace.reward, trace.error) for trace in job.traces] == [
        (None, "[task] RuntimeError: boot failed"),
        (1.0, None),
    ]
    assert len(attempts) == 2


@pytest.mark.parametrize(
    ("fault", "rollout_timeout", "reported"),
    [
        (
            RuntimeError("exited with code 137"),
            None,
            "[task] RuntimeError: exited with code 137",
        ),
        (
            ConnectionRefusedError(),
            None,
            "[task] TimeoutError: host-1 did not serve an environment within 1s",
        ),
        (
            ConnectionRefusedError(),
            0.2,
            "rollout timed out after 0.2s, before the agent started",
        ),
    ],
)
async def test_a_host_that_fails_a_run_is_replaced_and_closes_when_its_last_run_ends(
    fault: Exception, rollout_timeout: float | None, reported: str
) -> None:
    faults: dict[str, Exception] = {}
    closed = []
    numbers = itertools.count(1)

    def build(name: str) -> Environment:
        env = Environment(name)

        @env.template()
        async def step():
            yield "go"
            yield 1.0

        return env

    class Host(Runtime):
        config = RuntimeConfig(limits=RuntimeLimits(startup_timeout_s=1))

        def __init__(self, machine: Runtime) -> None:
            self.name = f"host-{next(numbers)}"
            self._machine = machine

        async def connect(self, port: int, /) -> Streams:
            if self.name in faults:
                raise faults[self.name]
            return await self._machine.connect(port)

    @asynccontextmanager
    async def place(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(build)(name, config, **wanted) as machine:
            host = Host(machine)
            yield host
        closed.append(host.name)

    working, release = asyncio.Event(), asyncio.Event()

    class Stays(Agent):
        async def __call__(self, run: Run) -> None:
            working.set()
            await release.wait()

    row = HudTask(env="sim", id="step")
    async with Shared(place, width=2) as pool:
        staying = asyncio.create_task(rollout(row, Stays(), runtime=pool))
        await working.wait()
        faults["host-1"] = fault
        failed = await rollout(
            row, ScriptedAgent("x"), runtime=pool, rollout_timeout=rollout_timeout
        )
        moved = await rollout(row, ScriptedAgent("x"), runtime=pool)
        assert closed == []
        release.set()
        stayed = await staying
        assert closed == ["host-1"]

    assert failed.error == reported
    assert (moved.runtime, moved.reward) == ("host-2", 1.0)
    assert (stayed.runtime, stayed.reward, stayed.error) == ("host-1", 1.0, None)


async def test_a_task_that_raises_does_not_cost_the_pool_its_host() -> None:
    events = []
    env = Environment("sim")

    @env.initialize
    async def up() -> None:
        events.append("up")

    @env.template()
    async def broken():
        raise RuntimeError("no such dataset")
        yield "go"

    async with Shared(LocalRuntime(env), width=1) as pool:
        first = await rollout(broken(), ScriptedAgent("x"), runtime=pool)
        second = await rollout(broken(), ScriptedAgent("x"), runtime=pool)

    assert first.error is not None and "no such dataset" in first.error
    assert (second.error, events) == (first.error, ["up"])


async def test_a_verifier_that_asks_for_the_same_host_shares_the_runs_own_lease() -> None:
    placed = []
    env = Environment("sim")

    @env.template()
    async def step():
        yield "go"
        yield 1.0

    @asynccontextmanager
    async def place(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        placed.append(name)
        async with LocalRuntime(env)(name, None, **wanted) as runtime:
            yield runtime

    config = {"resources": {"cpu": 1}}
    judge = HudTask(env="sim", id="step", runtime_config=config)
    row = HudTask(env="sim", id="step", runtime_config=config, verifier=judge)
    async with Shared(place, width=1) as pool:
        trace = await rollout(row, ScriptedAgent("x"), runtime=pool, rollout_timeout=10)

    assert (trace.reward, placed) == (1.0, ["sim"])


async def test_tasks_that_verify_on_each_others_hosts_do_not_wait_for_each_other() -> None:
    def build(name: str) -> Environment:
        env = Environment(name)

        @env.template()
        async def step():
            yield "go"
            yield 1.0

        return env

    @asynccontextmanager
    async def place(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(build)(name, None, **wanted) as runtime:
            yield runtime

    def row(env: str, judged_by: str) -> HudTask:
        judge = HudTask(env=judged_by, id="step", runtime_config={})
        return HudTask(env=env, id="step", slug=env, runtime_config={}, verifier=judge)

    working = [0]

    class Overlaps(Agent):
        async def __call__(self, run: Run) -> None:
            working[0] += 1
            await eventually(lambda: working[0] == 2)

    job = await Taskset("both", [row("a", "b"), row("b", "a")]).run(
        Overlaps(), runtime=Shared(place, width=1), rollout_timeout=10
    )

    assert [trace.reward for trace in job.traces] == [1.0, 1.0]
