from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from hud import Agent, Environment, HudTask, Run, Task, rollout
from hud.runtimes import LocalRuntime
from hud.types import Runtime, RuntimeConfig
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from hud.types import Provider

JUDGE_RUNTIME = RuntimeConfig(image="judge")


class NoSessionFiles:
    @asynccontextmanager
    async def snapshot(self, session_id: str) -> AsyncGenerator[Path | None]:
        yield None

    async def restore(self, session_id: str, source: Path) -> None:
        raise AssertionError("nothing was archived")


def runtimes(*envs: Environment) -> Provider:
    served = {env.name: env for env in envs}

    @asynccontextmanager
    async def place(task: Task) -> AsyncGenerator[Runtime]:
        assert isinstance(task, HudTask)
        unplaced = task.model_copy(update={"runtime_config": None})
        async with LocalRuntime(served[task.env])(unplaced) as runtime:
            yield Runtime(runtime.url, sessions=NoSessionFiles())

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


async def test_a_verifier_on_its_own_env_runs_after_the_actors_env_is_torn_down() -> None:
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
    assert events == ["actor up", "actor down", "judge up", "judge down"]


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
    ("grading", "verdict", "reward", "error", "graded"),
    [
        pytest.param(
            "raise",
            "check",
            1.0,
            ("[grading] ", "actor grade exploded"),
            True,
            id="the-actors-grader-raised",
        ),
        pytest.param(
            "scoreless",
            "check",
            1.0,
            ("[grading] ", "a grade needs a reward ('score'); got keys ['answer']"),
            True,
            id="a-scoreless-actor-grade",
        ),
        pytest.param(
            "score",
            "raise",
            0.0,
            ("[verifying] ", "verifier exploded"),
            False,
            id="the-verifier-raised",
        ),
        pytest.param(
            "score",
            "scoreless",
            0.0,
            ("[verifying] ", "a grade needs a reward ('score'); got keys ['verdict']"),
            False,
            id="a-scoreless-verdict",
        ),
        pytest.param("score", "zero", 0.0, None, True, id="a-zero-verdict"),
    ],
)
async def test_the_verdict_is_the_grade_whichever_side_fails(
    grading: str, verdict: str, reward: float, error: tuple[str, str] | None, graded: bool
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

    assert (trace.reward, trace.grade.is_error) == (reward, not graded)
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
            yield Runtime(runtime.url, sessions=NoSessionFiles())

    task = HudTask(
        env=actor.name,
        id="solve",
        verifier=HudTask(env="judge", id="verify", runtime_config=JUDGE_RUNTIME),
    )
    trace = await rollout(task, ScriptedAgent("secret"), runtime=actor_only)

    assert (trace.reward, trace.error, trace.grade.is_error) == (
        0.0,
        "[provisioning verifier] RuntimeError: no judge here",
        True,
    )


@pytest.mark.parametrize(
    ("held", "reward", "error", "events"),
    [
        pytest.param(
            "actor",
            0.0,
            "rollout timed out after 2s during actor cleanup",
            ["actor down"],
            id="in-the-actors-teardown-the-verifier-never-starts",
        ),
        pytest.param(
            "judge",
            1.0,
            "rollout timed out after 2s during cleanup",
            ["actor down", "judge up", "judge down"],
            id="in-the-verifiers-teardown-the-verdict-stands",
        ),
    ],
)
async def test_a_rollout_timeout_in_teardown_returns_and_lets_teardown_finish(
    held: str, reward: float, error: str, events: list[str]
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

    assert (trace.reward, trace.status, trace.error) == (reward, "timeout", error)
    await eventually(lambda: seen == events)


async def test_a_rollout_cancelled_in_the_actors_teardown_never_places_the_verifier() -> None:
    tearing_down = asyncio.Event()
    release = asyncio.Event()
    judged = asyncio.Event()
    actor = Environment("actor")
    judge = Environment("judge")

    @actor.shutdown
    async def actor_down() -> None:
        tearing_down.set()
        await release.wait()

    @judge.initialize
    async def judge_up() -> None:
        judged.set()

    pending = asyncio.create_task(
        rollout(verified(actor, judge), ScriptedAgent("secret"), runtime=runtimes(actor, judge))
    )
    await tearing_down.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    release.set()

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(judged.wait(), timeout=2)


async def test_a_separate_verifier_where_sessions_cannot_move_never_runs_the_agent() -> None:
    actor = Environment("actor")
    judge = Environment("judge")
    prompts = []

    class Records(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            prompts.append(prompt)

    trace = await rollout(verified(actor, judge), Records(), runtime=LocalRuntime(actor))

    assert (trace.status, prompts) == ("error", [])
    assert trace.error is not None
    assert trace.error.startswith("[provisioning] ValueError: Runtime cannot move the actor's")


def test_a_verifier_from_another_environment_needs_a_runtime_of_its_own() -> None:
    with pytest.raises(ValidationError, match="give it a runtime_config"):
        HudTask(env="actor", id="solve", verifier=HudTask(env="judge", id="verify"))
