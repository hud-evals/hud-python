from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from hud import Agent, Environment, HudTask, Run, rollout
from hud.runtimes import LocalRuntime
from hud.types import RuntimeConfig, Solution
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.serving import serving

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from hud.types import Provider, Runtime

JUDGE_RUNTIME = RuntimeConfig(image="judge")


def runtimes(*envs: Environment) -> Provider:
    served = {env.name: env for env in envs}

    def place(
        name: str, config: RuntimeConfig | None, /, **wanted: Any
    ) -> AbstractAsyncContextManager[Runtime]:
        if name not in served:
            raise ValueError(f"no {name} here")
        return LocalRuntime(served[name])(name, None, **wanted)

    return place


def verified(actor: Environment, judge: Environment) -> HudTask:

    @actor.template()
    async def solve():
        answer = yield "answer secret"
        yield {"score": 0.25, "answer": answer}

    @judge.template()
    async def verify():
        answer = yield ""
        yield 1.0 if answer == "secret" else 0.0

    return HudTask(
        env=actor.name,
        id="solve",
        verifier=HudTask(env=judge.name, id="verify", runtime_config=JUDGE_RUNTIME),
    )


async def test_a_verifier_on_its_own_env_grades_while_the_actors_env_is_up() -> None:
    events = []
    actor = Environment("actor")
    judge = Environment("judge")

    @actor.initialize
    async def actor_up() -> None:
        events.append("actor up")

    @actor.shutdown
    async def actor_down() -> None:
        events.append("actor down")

    @judge.initialize
    async def judge_up() -> None:
        events.append("judge up")

    @judge.shutdown
    async def judge_down() -> None:
        events.append("judge down")

    class Records(Agent):
        async def __call__(self, run: Run) -> None:
            events.append("agent ran")
            run.trace.content = "secret"

    trace = await rollout(verified(actor, judge), Records(), runtime=runtimes(actor, judge))

    assert (trace.reward, trace.status) == (1.0, "completed")
    assert events == ["actor up", "agent ran", "judge up", "judge down", "actor down"]


async def test_a_verifier_on_the_actors_env_grades_on_the_same_host() -> None:
    events = []
    env = Environment("reviewed")

    @env.initialize
    async def up() -> None:
        events.append("up")

    @env.shutdown
    async def down() -> None:
        events.append("down")

    @env.template()
    async def solve():
        answer = yield "answer secret"
        events.append("actor graded")
        yield {"score": 0.25, "answer": answer}

    @env.template()
    async def verify():
        answer = yield ""
        events.append("verifier graded")
        yield 1.0 if answer == "secret" else 0.0

    task = HudTask(env=env.name, id="solve", verifier=verify())
    trace = await rollout(task, ScriptedAgent("secret"), runtime=LocalRuntime(env))

    assert trace.reward == 1.0
    assert events == ["up", "actor graded", "verifier graded", "down"]


@pytest.mark.parametrize(
    ("grading", "actor_grade"),
    [
        pytest.param("score", ("score", "0.25"), id="the-actor-graded"),
        pytest.param("raise", ("error", "actor grade exploded"), id="the-actors-grader-raised"),
        pytest.param("scoreless", ("error", "'score': Field required"), id="a-scoreless-grade"),
    ],
)
async def test_the_verdict_is_the_grade_and_tells_how_the_actors_own_grading_went(
    grading: str, actor_grade: tuple[str, str]
) -> None:
    env = Environment("reviewed")

    @env.template()
    async def solve(grading: str):
        answer = yield "answer secret"
        if grading == "raise":
            raise RuntimeError("actor grade exploded")
        yield {"score": 0.25} if grading == "score" else {"answer": answer}

    @env.template()
    async def verify():
        answer = yield ""
        yield 1.0 if answer == "secret" else 0.0

    task = HudTask(env=env.name, id="solve", args={"grading": grading}, verifier=verify())
    trace = await rollout(task, ScriptedAgent("secret"), runtime=LocalRuntime(env))

    assert (trace.reward, trace.status, trace.error) == (1.0, "completed", None)
    assert trace.grade is not None
    key, told = actor_grade
    assert told in str(trace.grade.info["actor"][key])


async def test_the_trace_holds_nothing_of_the_verifiers_solution() -> None:
    env = Environment("reviewed")

    @env.template()
    async def solve():
        yield "answer the question"
        yield 1.0

    solution = Solution(answer="hidden from the trace")
    verifier = HudTask(env=env.name, id="solve", solution=solution)
    task = HudTask(env=env.name, id="solve", verifier=verifier)
    trace = await rollout(task, ScriptedAgent("yes"), runtime=LocalRuntime(env))

    assert trace.reward == 1.0
    assert "hidden from the trace" not in trace.model_dump_json()


async def test_a_verifier_that_raises_leaves_the_run_ungraded() -> None:
    env = Environment("reviewed")

    @env.template()
    async def solve():
        yield "answer secret"
        yield 0.25

    @env.template()
    async def verify():
        yield ""
        raise RuntimeError("verifier exploded")

    task = HudTask(env=env.name, id="solve", verifier=verify())
    trace = await rollout(task, ScriptedAgent("secret"), runtime=LocalRuntime(env))

    assert (trace.grade, trace.status) == (None, "error")
    assert "verifier exploded" in (trace.error or "")


@pytest.mark.parametrize("placement", ["provider", "address"])
async def test_a_verifier_that_cannot_be_placed_is_refused_before_the_agent_runs(
    placement: str,
) -> None:
    actor = Environment("actor")
    task = verified(actor, Environment("judge"))
    ran = []

    class Records(Agent):
        async def __call__(self, run: Run) -> None:
            ran.append(run)

    if placement == "provider":
        trace = await rollout(task, Records(), runtime=runtimes(actor))
        refusal = "no judge here"
    else:
        async with serving(actor) as served:
            trace = await rollout(task.at(served.name), Records())
        refusal = "'judge' needs a runtime"

    assert (trace.status, trace.grade, ran) == ("error", None, [])
    assert refusal in (trace.error or "")


@pytest.mark.parametrize("address", ["tcp://127.0.0.1:1", "hud"])
async def test_a_verifier_at_another_address_without_a_runtime_config_is_refused_before_the_agent(
    address: str,
) -> None:
    ran = []

    class Records(Agent):
        async def __call__(self, run: Run) -> None:
            ran.append(run)

    judge = HudTask(env="checked", id="check").at(address)
    row = HudTask(env="checked", id="check", verifier=judge)

    trace = await rollout(row, Records(), runtime=LocalRuntime(checked()))

    assert (trace.status, trace.grade, ran) == ("error", None, [])
    assert "'check' has an address of its own" in (trace.error or "")


async def test_a_rollout_timeout_in_the_verifiers_teardown_keeps_the_verdict() -> None:
    seen = []
    release = asyncio.Event()
    actor = Environment("actor")
    judge = Environment("judge")

    @actor.shutdown
    async def actor_down() -> None:
        seen.append("actor down")

    @judge.shutdown
    async def judge_down() -> None:
        await release.wait()
        seen.append("judge down")

    trace = await rollout(
        verified(actor, judge),
        ScriptedAgent("secret"),
        runtime=runtimes(actor, judge),
        rollout_timeout=2,
    )
    release.set()

    assert (trace.reward, trace.status) == (1.0, "timeout")
    await eventually(lambda: seen == ["judge down", "actor down"])


def test_a_verifier_from_another_environment_needs_a_runtime_of_its_own() -> None:
    with pytest.raises(ValidationError, match="give it a runtime_config"):
        HudTask(env="actor", id="solve", verifier=HudTask(env="judge", id="verify"))
