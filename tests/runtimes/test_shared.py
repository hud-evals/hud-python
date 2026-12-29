from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from hud import Agent, Environment, HudTask, Taskset, rollout
from hud.runtimes import LocalRuntime, Shared
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud import Run
    from hud.types import Runtime, RuntimeConfig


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
    async def sized(name: str, config: RuntimeConfig | None) -> AsyncGenerator[Runtime]:
        assert config is not None and config.resources is not None
        placed.append((name, config.resources.cpu))
        async with LocalRuntime(build)(name, None) as runtime:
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
    async def flaky(name: str, config: RuntimeConfig | None) -> AsyncGenerator[Runtime]:
        attempts.append(name)
        if len(attempts) == 1:
            raise RuntimeError("boot failed")
        async with LocalRuntime(env)(name, config) as runtime:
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


async def test_a_verifier_that_asks_for_the_same_host_shares_the_runs_own_lease() -> None:
    placed = []
    env = Environment("sim")

    @env.template()
    async def step():
        yield "go"
        yield 1.0

    @asynccontextmanager
    async def place(name: str, config: RuntimeConfig | None) -> AsyncGenerator[Runtime]:
        placed.append(name)
        async with LocalRuntime(env)(name, None) as runtime:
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
    async def place(name: str, config: RuntimeConfig | None) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(build)(name, None) as runtime:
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
