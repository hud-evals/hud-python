# No ``from __future__ import annotations``: the rollout reads the test agents' ``__call__``
# parameters at runtime.

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, ClassVar, Self

import pytest

from hud import Environment, Run, Setup, Task
from hud.agents import Agent
from hud.agents.types import AgentConfig
from hud.capabilities import Capability, CapabilityClient
from hud.runtime import LocalRuntime, Runtime, RuntimeConfig, RuntimeLimits
from hud.types import ImageContent, PromptMessage, TextContent
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.serving import serving


async def test_the_agent_is_handed_the_prompt_as_turns() -> None:
    env = Environment("prompts")

    @env.template()
    async def ask():
        yield [
            PromptMessage(role="assistant", content=TextContent(type="text", text="hi")),
            PromptMessage(
                role="user", content=ImageContent(type="image", data="aW1n", mimeType="image/png")
            ),
        ]
        yield 1.0

    handed = []

    class Reader(Agent):
        async def __call__(self, run: Run, prompt: list[PromptMessage]) -> None:
            handed.append([(m.role, getattr(m.content, "text", None)) for m in prompt])

    await ask().run(Reader())

    assert handed == [[("assistant", "hi"), ("user", None)]]


class OpenpiClient(CapabilityClient):
    protocol: ClassVar[str] = "openpi"

    @classmethod
    async def connect(cls, cap: Capability) -> Self:
        del cap
        return cls()

    async def close(self) -> None:
        pass


async def test_a_run_capability_replaces_the_environments_for_that_run() -> None:
    robot = Capability(name="robot", protocol="openpi", url="ws://127.0.0.1:9091")
    env = Environment("slots")
    env.add_capability(robot)

    @env.template()
    async def claim():
        slot = replace(robot, params={"token": "slot-7"})
        yield Setup("pick up the cube", capabilities=[slot])
        yield 1.0

    read = []

    class Robot(Agent):
        async def __call__(self, run: Run, prompt: str, robot: Capability[OpenpiClient]) -> None:
            read.append((prompt, robot.params))

    async with serving(env) as served:
        job = await claim().run(Robot(), runtime=Runtime(served.url))

    (trace,) = job.traces
    (recorded,) = [
        Setup.model_validate(step.task_call.result)
        for step in trace.steps
        if step.task_call is not None and step.task_call.phase == "setup"
    ]
    assert read == [("pick up the cube", {"token": "slot-7"})]
    assert recorded.capabilities == [robot]


@pytest.mark.parametrize(
    ("prompt", "robots", "refusal"),
    [
        pytest.param("go", 0, "needs exactly one openpi capability for 'robot'", id="no-robot"),
        pytest.param("go", 2, "needs exactly one openpi capability for 'robot'", id="two-robots"),
        pytest.param(
            [{"role": "user", "content": {"type": "image", "data": "aW1n", "mimeType": "x"}}],
            1,
            "takes one user text turn; the task's prompt is user image",
            id="an-image-prompt",
        ),
    ],
)
async def test_a_task_that_cannot_supply_what_the_agent_declares_never_runs_it(
    prompt: Any, robots: int, refusal: str
) -> None:
    env = Environment("bare")
    for index in range(robots):
        env.add_capability(
            Capability(
                name=f"robot-{index}", protocol="openpi", url=f"ws://127.0.0.1:{9091 + index}"
            )
        )

    @env.template()
    async def ask():
        yield prompt
        yield 1.0

    ran = []

    class Robot(Agent):
        async def __call__(self, run: Run, prompt: str, robot: Capability[OpenpiClient]) -> None:
            ran.append(run)

    job = await ask().run(Robot(), runtime=LocalRuntime(env))

    (trace,) = job.traces
    assert (trace.status, ran) == ("error", [])
    assert trace.error is not None
    assert f"Robot {refusal}" in trace.error


@pytest.mark.parametrize(
    ("grade", "reward", "content", "status", "error"),
    [
        pytest.param(
            {"score": 0.0, "content": "the env broke", "isError": True},
            0.0,
            "the env broke",
            "completed",
            "the env broke",
            id="a-frame-marked-as-an-error",
        ),
        pytest.param(
            {"score": True},
            0.0,
            "not graded",
            "error",
            "'score'",
            id="a-boolean-score",
        ),
        pytest.param(
            {"done": True},
            0.0,
            "not graded",
            "error",
            "'score'",
            id="a-frame-without-a-score",
        ),
        pytest.param(
            {"reward": 1.0},
            0.0,
            "not graded",
            "error",
            "'score'",
            id="a-frame-naming-the-reward-by-its-field",
        ),
        pytest.param(
            {"score": 1.0, "reward": 0.5},
            0.0,
            "not graded",
            "error",
            "'reward' is not a grade key",
            id="a-frame-with-both-score-and-reward",
        ),
        pytest.param(
            {"score": 1.0, "content": {"detail": 1}},
            0.0,
            "not graded",
            "error",
            "'content'",
            id="a-frame-with-a-non-string-content",
        ),
    ],
)
async def test_what_the_task_grades_with_is_the_runs_reward_or_its_error(
    grade: Any, reward: float, content: str | None, status: str, error: str | None
) -> None:
    env = Environment("grades")

    @env.template()
    async def grade_it():
        yield "go"
        yield grade

    job = await grade_it().run(ScriptedAgent("x"))

    (trace,) = job.traces
    assert (trace.reward, trace.grade.content, trace.status) == (reward, content, status)
    assert (trace in job.errors) is (error is not None)
    if error is None:
        assert trace.error is None
    else:
        assert trace.error is not None
        assert error in trace.error
    assert (trace.error or "").startswith("[grading] ") is (status == "error")


async def test_a_task_that_ends_without_a_reward_is_an_error_grade() -> None:
    env = Environment("unrewarded")

    @env.template()
    async def forgets():
        yield "go"

    job = await forgets().run(ScriptedAgent("x"))

    (trace,) = job.traces
    assert trace in job.errors
    assert trace.grade.content == "task 'forgets' ended without yielding a reward"


async def test_the_recorded_setup_holds_no_capability_credentials() -> None:
    env = Environment("credentialed")
    env.add_capability(Capability.mcp(url="http://127.0.0.1:9/mcp", auth_token="secret-token"))

    @env.template()
    async def solve():
        yield "go"
        yield 1.0

    (trace,) = (await solve().run(ScriptedAgent("x"))).traces

    assert "secret-token" not in trace.model_dump_json()


async def test_an_agent_that_raises_before_answering_is_graded_on_no_answer() -> None:
    class Raises(Agent):
        async def __call__(self, run: Run) -> None:
            raise RuntimeError("agent exploded")

    job = await Task(env="checked", id="check").run(Raises(), runtime=LocalRuntime(checked()))

    (trace,) = job.traces
    assert (trace.reward, trace.status, job.errors) == (0.0, "error", [])
    assert trace.error is not None
    assert trace.error.startswith("[agent loop] ")
    assert "agent exploded" in trace.error


@pytest.mark.parametrize(
    "error",
    [RuntimeError("agent exploded"), TimeoutError("agent exploded")],
    ids=["an-error", "its-own-timeout"],
)
async def test_an_agent_that_raises_after_answering_keeps_its_grade(error: Exception) -> None:
    class RaisesAfter(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"
            raise error

    job = await Task(env="checked", id="check").run(RaisesAfter(), runtime=LocalRuntime(checked()))

    (trace,) = job.traces
    assert (trace.reward, trace.status, job.reward) == (1.0, "error", 1.0)
    assert trace.error is not None
    assert trace.error.startswith("[agent loop] ")
    assert "agent exploded" in trace.error


@pytest.mark.parametrize(
    ("agent_timeout", "task_timeout"),
    [(0.3, None), (30, 0.3)],
    ids=["the-agents-own", "the-tasks-over-the-agents"],
)
async def test_the_agent_timeout_stops_the_agent_and_still_grades(
    agent_timeout: float, task_timeout: float | None
) -> None:
    class AnswersThenWaits(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"
            await asyncio.sleep(30)

    task = Task(env="checked", id="check")
    if task_timeout is not None:
        task.agent_config = {"timeout_seconds": task_timeout}
    agent = AnswersThenWaits(AgentConfig(timeout_seconds=agent_timeout))
    job = await task.run(agent, runtime=LocalRuntime(checked()))

    (trace,) = job.traces
    assert (trace.reward, trace.status) == (1.0, "timeout")
    assert trace.error is not None
    assert "agent timed out" in trace.error


async def test_a_timed_out_run_whose_grading_then_fails_stays_timed_out() -> None:
    env = Environment("late")

    @env.template()
    async def fails_to_grade():
        yield "go"
        raise RuntimeError("grader exploded")

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            await asyncio.sleep(30)

    job = await Task(env="late", id="fails_to_grade").run(
        Waits(AgentConfig(timeout_seconds=0.3)), runtime=LocalRuntime(env)
    )

    (trace,) = job.traces
    assert trace.status == "timeout"
    assert trace.error is not None
    assert "grader exploded" in trace.error


async def test_a_grader_that_raises_leaves_the_run_ungraded() -> None:
    env = Environment("broken")

    @env.template()
    async def grade_raises():
        yield "go"
        raise RuntimeError("grader exploded")
        yield 0.0

    job = await grade_raises().run(ScriptedAgent("x"))

    (trace,) = job.traces
    assert (trace.reward, trace.status, job.errors) == (0.0, "error", [trace])
    assert trace.error is not None
    assert trace.error.startswith("[grading] ")
    assert "grader exploded" in trace.error


@pytest.mark.parametrize(
    ("template", "phase"),
    [
        ("slow_start", "starting task"),
        ("slow_agent", "agent loop"),
        ("slow_grade", "grading"),
    ],
)
async def test_the_rollout_timeout_ends_the_run_naming_its_phase_and_stops_the_env(
    template: str, phase: str
) -> None:
    events = []
    env = Environment("slow")

    @env.shutdown
    async def stop() -> None:
        events.append("stopped")

    @env.template()
    async def slow_start():
        await asyncio.sleep(30)
        yield "never"
        yield 1.0

    @env.template()
    async def slow_agent():
        yield "take your time"
        yield 1.0

    @env.template()
    async def slow_grade():
        yield "go"
        await asyncio.sleep(30)
        yield 1.0

    class WaitsWhenAsked(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            run.trace.content = "done"
            if prompt == "take your time":
                await asyncio.sleep(30)

    job = await Task(env="slow", id=template).run(
        WaitsWhenAsked(), runtime=LocalRuntime(env), rollout_timeout=2
    )

    (trace,) = job.traces
    assert (trace.reward, trace.status, trace.error) == (
        0.0,
        "timeout",
        f"rollout timed out after 2s during {phase}",
    )
    assert job.errors == [trace]
    await eventually(lambda: events == ["stopped"])


@pytest.mark.parametrize("stage", ["placement", "agent"])
@pytest.mark.parametrize("stop", ["timeout", "cancel"])
async def test_a_rollout_stops_advancing_when_a_stage_returns_during_shutdown(
    stage: str, stop: str
) -> None:
    env = Environment("late")
    waiting = asyncio.Event()
    released = asyncio.Event()
    events: list[str] = []

    async def finish_on_cancel() -> None:
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return

    @env.template()
    async def solve():
        events.append("setup")
        yield "solve"
        events.append("grade")
        yield 1.0

    @asynccontextmanager
    async def place(task: Task) -> AsyncGenerator[Runtime]:
        try:
            async with LocalRuntime(env)(task) as runtime:
                if stage == "placement":
                    await finish_on_cancel()
                yield runtime
        finally:
            released.set()

    class Answer(Agent):
        async def __call__(self, run: Run) -> None:
            events.append("agent")
            if stage == "agent":
                await finish_on_cancel()

    pending = asyncio.create_task(
        solve().run(Answer(), runtime=place, rollout_timeout=1 if stop == "timeout" else None)
    )
    await asyncio.wait_for(waiting.wait(), 5)
    if stop == "cancel":
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        (trace,) = (await pending).traces
        assert trace.status == "timeout"
    await asyncio.wait_for(released.wait(), 5)
    assert events == ([] if stage == "placement" else ["setup", "agent"])


async def test_a_rollout_cancelled_on_an_env_served_elsewhere_closes_its_task_there() -> None:
    events = []
    env = Environment("served")

    @env.template()
    async def wait():
        try:
            yield "go"
            yield 1.0
        finally:
            events.append("task closed")

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            events.append("prompted")
            await asyncio.sleep(30)

    async with serving(env) as served:
        pending = asyncio.create_task(wait().run(Waits(), runtime=Runtime(served.url)))
        await eventually(lambda: events == ["prompted"])
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        await eventually(lambda: events == ["prompted", "task closed"])


@pytest.mark.parametrize("template", ["wait", "slow_start"])
async def test_a_rollout_timed_out_on_an_env_served_elsewhere_closes_its_task_there(
    template: str,
) -> None:
    events = []
    env = Environment("served")

    @env.template()
    async def wait():
        try:
            yield "go"
            yield 1.0
        finally:
            events.append("task closed")

    @env.template()
    async def slow_start():
        try:
            await asyncio.sleep(30)
            yield "never"
            yield 1.0
        finally:
            events.append("task closed")

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            await asyncio.sleep(30)

    task = Task(env="served", id=template)
    async with serving(env) as served:
        job = await task.run(Waits(), runtime=Runtime(served.url), rollout_timeout=0.3)

        await eventually(lambda: events == ["task closed"])
    (trace,) = job.traces
    assert (trace.status, trace.runtime) == ("timeout", served.url)


async def test_the_rollout_timeout_ends_a_run_still_being_provisioned() -> None:
    @asynccontextmanager
    async def never_ready(task: Task) -> AsyncGenerator[Runtime]:
        await asyncio.sleep(30)
        yield Runtime("tcp://127.0.0.1:1")

    task = Task(env="checked", id="check")
    job = await task.run(ScriptedAgent("yes"), runtime=never_ready, rollout_timeout=0.3)

    (trace,) = job.traces
    assert (trace.status, trace.runtime) == ("timeout", None)
    assert trace.error is not None
    assert "during provisioning" in trace.error


async def test_a_placement_failure_shows_the_notes_its_provider_attached() -> None:
    @asynccontextmanager
    async def fails_to_start(task: Task) -> AsyncGenerator[Runtime]:
        error = RuntimeError("env exited")
        error.add_note("env output: no module named sums")
        raise error
        yield Runtime("tcp://127.0.0.1:1")

    job = await Task(env="checked", id="check").run(ScriptedAgent("yes"), runtime=fails_to_start)

    (trace,) = job.traces
    assert trace.error is not None
    assert "env output: no module named sums" in trace.error


async def test_a_limit_the_placed_runtime_applied_that_does_not_fit_errors_the_run() -> None:
    applied = RuntimeConfig(limits=RuntimeLimits(run_timeout_s=600))
    placed = Runtime("tcp://127.0.0.1:1", config=applied)

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=placed, rollout_timeout=60
    )

    (trace,) = job.traces
    assert trace.status == "error"
    assert trace.error is not None
    assert "runtime_config.limits.run_timeout_s (600s) must be less than rollout_timeout" in (
        trace.error
    )


async def test_a_rollout_timeout_in_teardown_keeps_the_grade_and_lets_teardown_finish() -> None:
    release = asyncio.Event()
    events = []

    @asynccontextmanager
    async def slow_to_stop(task: Task) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(checked())(task) as runtime:
            yield runtime
        await release.wait()
        events.append("torn down")

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=slow_to_stop, rollout_timeout=2
    )
    release.set()

    (trace,) = job.traces
    assert (trace.reward, trace.status) == (1.0, "timeout")
    assert trace.error is not None
    assert "during actor cleanup" in trace.error
    await eventually(lambda: events == ["torn down"])
