from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from hud import Environment, HudTask, Task, rollout
from hud.runtimes import LocalRuntime
from hud.types import RuntimeConfig
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud.types import Provider, Runtime

JUDGE_RUNTIME = RuntimeConfig(image="judge")


def runtimes(*envs: Environment) -> Provider:
    served = {env.name: env for env in envs}

    def place(task: Task) -> AbstractAsyncContextManager[Runtime]:
        assert isinstance(task, HudTask)
        return LocalRuntime(served[task.env])(task.model_copy(update={"runtime_config": None}))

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


async def test_a_verifier_on_its_own_env_grades_while_the_actors_env_is_still_up() -> None:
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

    trace = await rollout(
        verified(actor, judge), ScriptedAgent("secret"), runtime=runtimes(actor, judge)
    )

    assert (trace.reward, trace.status) == (1.0, "completed")
    assert events == ["actor up", "judge up", "judge down", "actor down"]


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
    ("grading", "verdict", "reward", "error"),
    [
        pytest.param(
            "raise",
            "check",
            1.0,
            ("[grading] ", "actor grade exploded"),
            id="the-actors-grader-raised",
        ),
        pytest.param(
            "scoreless",
            "check",
            1.0,
            ("[grading] ", "'score': Field required"),
            id="a-scoreless-actor-grade",
        ),
        pytest.param(
            "score",
            "raise",
            None,
            ("[verifying] ", "verifier exploded"),
            id="the-verifier-raised",
        ),
        pytest.param(
            "score",
            "scoreless",
            None,
            ("[verifying] ", "'score': Field required"),
            id="a-scoreless-verdict",
        ),
        pytest.param("score", "zero", 0.0, None, id="a-zero-verdict"),
    ],
)
async def test_the_verdict_is_the_grade_whichever_side_fails(
    grading: str, verdict: str, reward: float | None, error: tuple[str, str] | None
) -> None:
    actor = Environment("actor")
    judge = Environment("judge")

    @actor.template()
    async def solve(grading: str):
        answer = yield "answer secret"
        if grading == "raise":
            raise RuntimeError("actor grade exploded")
        yield {"score": 0.25, "answer": answer} if grading == "score" else {"answer": answer}

    @judge.template()
    async def verify(verdict: str):
        answer = yield ""
        if verdict == "raise":
            raise RuntimeError("verifier exploded")
        if verdict == "scoreless":
            yield {"verdict": "pass"}
        else:
            yield 1.0 if verdict == "check" and answer == "secret" else 0.0

    task = HudTask(
        env=actor.name,
        id="solve",
        args={"grading": grading},
        verifier=HudTask(
            env=judge.name, id="verify", args={"verdict": verdict}, runtime_config=JUDGE_RUNTIME
        ),
    )
    trace = await rollout(task, ScriptedAgent("secret"), runtime=runtimes(actor, judge))

    assert trace.reward == reward
    if error is None:
        assert trace.error is None
    else:
        phase, phrase = error
        assert trace.error is not None
        assert trace.error.startswith(phase)
        assert phrase in trace.error


async def test_a_verifier_that_cannot_be_placed_leaves_the_run_ungraded() -> None:
    actor = Environment("actor")

    @actor.template()
    async def solve():
        answer = yield "answer secret"
        yield {"score": 0.25, "answer": answer}

    @asynccontextmanager
    async def actor_only(task: Task) -> AsyncGenerator[Runtime]:
        if task.runtime_config is not None:
            raise RuntimeError("no judge here")
        async with LocalRuntime(actor)(task) as runtime:
            yield runtime

    task = HudTask(
        env=actor.name,
        id="solve",
        verifier=HudTask(env="judge", id="verify", runtime_config=JUDGE_RUNTIME),
    )
    trace = await rollout(task, ScriptedAgent("secret"), runtime=actor_only)

    assert (trace.reward, trace.error) == (
        None,
        "[verifying] RuntimeError: no judge here",
    )


@pytest.mark.parametrize(
    ("held", "phase"),
    [("judge", "verifying"), ("actor", "cleanup")],
    ids=["the-verifiers", "the-actors"],
)
async def test_a_rollout_timeout_in_teardown_keeps_the_verdict_and_lets_teardown_finish(
    held: str, phase: str
) -> None:
    seen = []
    release = asyncio.Event()
    actor = Environment("actor")
    judge = Environment("judge")

    @actor.shutdown
    async def actor_down() -> None:
        if held == "actor":
            await release.wait()
        seen.append("actor down")

    @judge.initialize
    async def judge_up() -> None:
        seen.append("judge up")

    @judge.shutdown
    async def judge_down() -> None:
        if held == "judge":
            await release.wait()
        seen.append("judge down")

    trace = await rollout(
        verified(actor, judge),
        ScriptedAgent("secret"),
        runtime=runtimes(actor, judge),
        rollout_timeout=2,
    )
    release.set()

    assert (trace.reward, trace.status, trace.error) == (
        1.0,
        "timeout",
        f"rollout timed out after 2s during {phase}",
    )
    await eventually(lambda: seen == ["judge up", "judge down", "actor down"])


def test_a_verifier_from_another_environment_needs_a_runtime_of_its_own() -> None:
    with pytest.raises(ValidationError, match="give it a runtime_config"):
        HudTask(env="actor", id="solve", verifier=HudTask(env="judge", id="verify"))
