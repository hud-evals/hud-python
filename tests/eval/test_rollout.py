import asyncio
import contextlib
import json
import math
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, ClassVar, Literal

import pytest
from pydantic import JsonValue, SecretStr, ValidationError

from hud import Agent, Environment, HudTask, Run, Setup, Taskset, Trace, rollout
from hud.agents.none import NoneAgent
from hud.agents.types import LLMConfig, SystemPrompt, ToolStep
from hud.capabilities import MCP
from hud.runtimes import LocalRuntime
from hud.types import (
    AgentConfig,
    Capability,
    ImageContent,
    PromptMessage,
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    Step,
    TaskStep,
    TextContent,
    ToolCall,
    ToolResult,
    UserStep,
)
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.fixtures.formats import Quiz
from tests.fixtures.services import FakeServices
from tests.serving import serving


async def test_the_agent_is_handed_the_prompt_as_turns() -> None:
    env = Environment("prompts")

    @env.template()
    async def ask():
        yield [
            PromptMessage(role="assistant", content=TextContent(text="hi")),
            PromptMessage(role="user", content=ImageContent(data="aW1n", mime_type="image/png")),
        ]
        yield 1.0

    handed = []

    class Reader(Agent):
        async def __call__(self, run: Run, prompt: list[PromptMessage]) -> None:
            handed.append([(m.role, getattr(m.content, "text", None)) for m in prompt])

    await rollout(ask(), Reader(), runtime=LocalRuntime(env))

    assert handed == [[("assistant", "hi"), ("user", None)]]


class OpenPI(Capability):
    protocol: Literal["openpi"] = "openpi"
    token: str | None = None


async def test_a_row_format_that_opens_no_runtime_runs_without_one() -> None:
    task = Quiz(slug="capital", question="What is the capital of France?", expected="Paris")
    trace = await rollout(task, ScriptedAgent("Paris"))

    assert (trace.status, trace.reward, trace.runtime) == ("completed", 1.0, None)
    assert trace.grade is not None
    assert trace.grade.info == {"asked": ["What is the capital of France?"]}
    (setup,) = [
        step.task_call
        for step in trace.steps
        if isinstance(step, TaskStep) and step.task_call.phase == "setup"
    ]
    assert (setup.name, setup.arguments) == (
        "capital",
        {"question": "What is the capital of France?"},
    )


async def test_a_run_capability_replaces_the_environments_for_that_run() -> None:
    robot = OpenPI(name="robot", url="ws://127.0.0.1:9091")
    env = Environment("slots")
    env.add_capability(robot)

    @env.template()
    async def claim():
        slot = robot.model_copy(update={"token": "slot-7"})
        yield Setup("pick up the cube", capabilities=[slot])
        yield 1.0

    read = []

    class Robot(Agent):
        async def __call__(self, run: Run, prompt: str, robot: OpenPI) -> None:
            read.append((prompt, robot.token))

    async with serving(env) as served:
        trace = await rollout(claim().at(served.name), Robot())

    (recorded,) = [
        step.task_call.result
        for step in trace.steps
        if isinstance(step, TaskStep) and step.task_call.phase == "setup"
    ]
    assert (read, trace.runtime) == ([("pick up the cube", "slot-7")], served.name)
    assert isinstance(recorded, dict)
    assert recorded["capabilities"] == [{"name": "robot", "protocol": "openpi", "observations": {}}]
    assert "slot-7" not in trace.model_dump_json()


async def test_an_agent_with_a_parameter_no_run_can_supply_is_refused_before_anything_starts(
    reporting: FakeServices,
) -> None:
    placed: list[str] = []

    @asynccontextmanager
    async def placing(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        placed.append(name)
        async with LocalRuntime(checked())(name, config, **wanted) as runtime:
            yield runtime

    class Counter(Agent):
        async def __call__(self, run: Run, attempts: int) -> None: ...

    class Forwarder(Agent):
        async def __call__(self, run: Run, **kwargs: Any) -> None: ...

    row = HudTask(env="checked", id="check", slug="plain")
    with pytest.raises(TypeError, match=r"Counter\.__call__: 'attempts' is <class 'int'>"):
        await rollout(row, Counter(), runtime=placing)
    with pytest.raises(TypeError, match=r"Forwarder\.__call__: 'kwargs' is typing\.Any"):
        await Taskset("rows", [row]).run(Forwarder(), runtime=placing)

    assert (placed, reporting.requests()) == ([], [])


@pytest.mark.parametrize(
    ("prompt", "robots", "refusal"),
    [
        pytest.param("go", 0, "'robot': expected exactly one openpi capability", id="no-robot"),
        pytest.param("go", 2, "'robot': expected exactly one openpi capability", id="two-robots"),
        pytest.param(
            [{"role": "user", "content": {"type": "image", "data": "aW1n", "mime_type": "x"}}],
            1,
            "'prompt': the prompt is not one text message from the user",
            id="an-image-prompt",
        ),
    ],
)
async def test_a_task_that_cannot_supply_what_the_agent_declares_never_runs_it(
    prompt: Any, robots: int, refusal: str
) -> None:
    env = Environment("bare")
    for index in range(robots):
        env.add_capability(OpenPI(name=f"robot-{index}", url=f"ws://127.0.0.1:{9091 + index}"))

    @env.template()
    async def ask():
        yield prompt
        yield 1.0

    ran = []

    class Robot(Agent):
        async def __call__(self, run: Run, prompt: str, robot: OpenPI) -> None:
            ran.append(run)

    trace = await rollout(ask(), Robot(), runtime=LocalRuntime(env))

    assert (trace.status, ran) == ("error", [])
    assert trace.error is not None
    assert f"Robot cannot take {refusal}" in trace.error


@pytest.mark.parametrize(
    ("grade", "error"),
    [
        pytest.param(
            {"score": 0.0, "content": "the env broke", "isError": True},
            "could not be graded: the env broke",
            id="a-frame-marked-as-an-error",
        ),
        pytest.param({"score": True}, "'score'", id="a-boolean-score"),
        pytest.param({"done": True}, "'score'", id="a-frame-without-a-score"),
        pytest.param({"reward": 1.0}, "'score'", id="a-frame-naming-the-reward-by-its-field"),
        pytest.param(
            {"score": 1.0, "reward": 0.5},
            "'reward' is not a grade key",
            id="a-frame-with-both-score-and-reward",
        ),
        pytest.param(
            {"score": 1.0, "content": {"detail": 1}},
            "'content'",
            id="a-frame-with-a-non-string-content",
        ),
    ],
)
async def test_a_yield_that_is_not_a_verdict_leaves_the_run_ungraded(
    grade: Any, error: str
) -> None:
    env = Environment("grades")

    @env.template()
    async def grade_it():
        yield "go"
        yield grade

    trace = await rollout(grade_it(), ScriptedAgent("x"), runtime=LocalRuntime(env))

    assert (trace.reward, trace.grade, trace.status) == (None, None, "error")
    assert trace.error is not None
    assert trace.error.startswith("[task] ")
    assert error in trace.error


async def test_a_task_that_ends_without_a_reward_leaves_the_run_ungraded() -> None:
    env = Environment("unrewarded")

    @env.template()
    async def forgets():
        yield "go"

    trace = await rollout(forgets(), ScriptedAgent("x"), runtime=LocalRuntime(env))

    assert (trace.grade, trace.status) == (None, "error")
    assert "task 'forgets' ended without yielding a reward" in (trace.error or "")


async def test_the_recorded_setup_holds_no_capability_credentials() -> None:
    env = Environment("credentialed")
    url = "http://127.0.0.1:9/mcp?key=secret-in-url"
    env.add_capability(MCP(name="tools", url=url, auth_token="secret-token"))

    @env.template()
    async def solve():
        yield "go"
        yield 1.0

    trace = await rollout(solve(), ScriptedAgent("x"), runtime=LocalRuntime(env))

    assert "secret" not in trace.model_dump_json()


async def test_an_agent_that_raises_before_answering_is_graded_on_no_answer() -> None:
    class Raises(Agent):
        async def __call__(self, run: Run) -> None:
            raise RuntimeError("agent exploded")

    trace = await rollout(
        HudTask(env="checked", id="check"), Raises(), runtime=LocalRuntime(checked())
    )

    assert (trace.reward, trace.status) == (0.0, "error")
    assert trace.error is not None
    assert trace.error.startswith("[agent] ")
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

    trace = await rollout(
        HudTask(env="checked", id="check"), RaisesAfter(), runtime=LocalRuntime(checked())
    )

    assert (trace.reward, trace.status) == (1.0, "error")
    assert trace.error is not None
    assert trace.error.startswith("[agent] ")
    assert "agent exploded" in trace.error


class RobotStep(Step):
    schema_tag: ClassVar[str] = "robot.step.v1"
    source: Literal["robot"] = "robot"
    joints: list[float]


async def test_a_saved_trace_loads_back_with_an_agents_own_kind_of_step() -> None:
    class Robot(Agent):
        async def __call__(self, run: Run) -> None:
            run.record(RobotStep(joints=[0.5]))
            run.record(ToolStep(call=ToolCall(name="grip"), result=ToolResult(content=[])))
            run.trace.content = "yes"

    task = HudTask(env="checked", id="check")
    trace = await rollout(task, Robot(), runtime=LocalRuntime(checked()))

    saved = trace.model_dump_json()
    loaded = Trace[TaskStep | UserStep | RobotStep | ToolStep].model_validate_json(saved)
    assert [type(step) for step in loaded.steps] == [
        TaskStep,
        UserStep,
        RobotStep,
        ToolStep,
        TaskStep,
    ]
    assert loaded.model_dump() == trace.model_dump()


async def test_a_step_error_the_agent_recovered_from_is_not_the_runs_error(
    reporting: FakeServices,
) -> None:
    class Recovers(Agent):
        async def __call__(self, run: Run) -> None:
            run.record(ToolStep(call=ToolCall(name="look"), error="tool call failed"))
            run.trace.content = "yes"

    await rollout(HudTask(env="checked", id="check"), Recovers(), runtime=LocalRuntime(checked()))

    (exited,) = reporting.bodies("api", "POST", "/v2/trace/{id}/exit")
    assert (exited["status"], exited["reward"], "error" in exited) == ("completed", 1.0, False)


@pytest.mark.parametrize(
    ("agent_timeout", "task_timeout"),
    [(0.3, None), (30, 0.3)],
    ids=["the-runs", "the-tasks-over-the-runs"],
)
async def test_the_agent_timeout_stops_the_agent_and_still_grades(
    agent_timeout: float, task_timeout: float | None
) -> None:
    class AnswersThenWaits(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"
            await asyncio.sleep(30)

    trace = await rollout(
        HudTask(env="checked", id="check", timeout=task_timeout),
        AnswersThenWaits(),
        runtime=LocalRuntime(checked()),
        agent_timeout=agent_timeout,
    )

    assert (trace.reward, trace.status) == (1.0, "timeout")
    assert trace.error == "agent timed out after 0.3s"


def test_an_agent_has_the_settings_its_base_names() -> None:
    class PolicyConfig(AgentConfig):
        checkpoint: str = "step-0"

    class Policy(Agent[PolicyConfig]):
        async def __call__(self, run: Run) -> None: ...

    assert Policy().config == PolicyConfig(checkpoint="step-0")
    saved: dict[str, JsonValue] = {"type": "Policy", "config": {"checkpoint": "step-9"}}
    assert Policy.load(saved).config == PolicyConfig(checkpoint="step-9")


@pytest.mark.parametrize("value", [object(), SecretStr("hunter2"), math.inf])
def test_an_undeclared_setting_that_is_not_json_is_refused(value: object) -> None:
    with pytest.raises(ValidationError, match="checkpoint"):
        AgentConfig.model_validate({"checkpoint": value})


async def test_a_saved_rows_settings_go_over_the_agents_for_that_row_only(tmp_path: Path) -> None:
    class PolicyConfig(AgentConfig):
        checkpoint: str
        temperature: float = 0.0

    seen: dict[str, PolicyConfig] = {}

    class Policy(Agent[PolicyConfig]):
        async def __call__(self, run: Run) -> None:
            seen[run.trace.slug or ""] = self.config

    warm = PolicyConfig.model_validate({"checkpoint": "step-9"})
    rows = [
        HudTask(env="checked", id="check", slug="plain"),
        HudTask(env="checked", id="check", slug="warm", agent_config=warm),
    ]
    saved = Taskset.from_file(Taskset("rows", rows).to_file(tmp_path / "rows.json"), HudTask)
    agent = Policy(PolicyConfig(checkpoint="step-1", temperature=0.5))

    await saved.run(agent, runtime=LocalRuntime(checked()))

    assert seen == {
        "plain": PolicyConfig(checkpoint="step-1", temperature=0.5),
        "warm": PolicyConfig(checkpoint="step-9", temperature=0.5),
    }


@pytest.mark.parametrize(
    ("row_prompt", "used"),
    [
        ("Be brief.", SystemPrompt(text="Cite files.\n\nBe brief.", replace=True)),
        ({"text": "Be brief.", "replace": True}, SystemPrompt(text="Be brief.", replace=True)),
        ("", SystemPrompt(text="Cite files.", replace=True)),
        (None, SystemPrompt(text="Cite files.", replace=True)),
    ],
    ids=["text-adds", "replace-takes-over", "empty-adds-nothing", "null-adds-nothing"],
)
async def test_a_rows_system_prompt_adds_to_the_agents_unless_it_replaces(
    row_prompt: JsonValue, used: SystemPrompt, tmp_path: Path
) -> None:
    seen: list[SystemPrompt | None] = []

    class Records(Agent[LLMConfig]):
        async def __call__(self, run: Run) -> None:
            seen.append(self.config.system_prompt)

    source = tmp_path / "rows.json"
    row = {"env": "checked", "id": "check", "agent_config": {"system_prompt": row_prompt}}
    source.write_text(json.dumps([row]))
    saved = Taskset.from_file(source, HudTask).to_file(tmp_path / "saved.json")
    agent = Records(LLMConfig(system_prompt=SystemPrompt(text="Cite files.", replace=True)))

    await Taskset.from_file(saved, HudTask).run(agent, runtime=LocalRuntime(checked()))

    assert seen == [used]


async def test_an_agent_without_a_config_of_its_own_takes_whatever_a_row_sets() -> None:
    seen: list[dict[str, JsonValue]] = []

    class Scripted(Agent):
        async def __call__(self, run: Run) -> None:
            seen.append(self.config.model_dump())

    config = AgentConfig.model_validate({"checkpoint": "step-9"})
    row = HudTask(env="checked", id="check", agent_config=config)
    await rollout(row, Scripted(), runtime=LocalRuntime(checked()))

    assert seen == [{"checkpoint": "step-9"}]


@pytest.mark.parametrize("named", ["model", "system_prompt"])
async def test_a_row_setting_the_agent_does_not_have_is_refused_before_anything_runs(
    named: str,
) -> None:
    ran: list[str | None] = []

    class PolicyConfig(AgentConfig, extra="forbid"):
        checkpoint: str = "step-0"

    class Policy(Agent[PolicyConfig]):
        async def __call__(self, run: Run) -> None:
            ran.append(run.trace.slug)

    plain = HudTask(env="checked", id="check", slug="plain")
    config = LLMConfig.model_validate({named: "text"})
    rows = Taskset(
        "rows", [plain, plain.model_copy(update={"slug": "led", "agent_config": config})]
    )

    with pytest.raises(ValueError, match=f"(?s)'led'.*{named}"):
        await rows.run(Policy(), runtime=LocalRuntime(checked()))

    assert ran == []
    job = await rows.run(NoneAgent(), runtime=LocalRuntime(checked()))
    assert job.errors == []


async def test_a_timed_out_run_whose_grading_then_fails_stays_timed_out() -> None:
    env = Environment("late")

    @env.template()
    async def fails_to_grade():
        yield "go"
        raise RuntimeError("grader exploded")

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            await asyncio.sleep(30)

    trace = await rollout(
        HudTask(env="late", id="fails_to_grade"),
        Waits(),
        runtime=LocalRuntime(env),
        agent_timeout=0.3,
    )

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

    trace = await rollout(grade_raises(), ScriptedAgent("x"), runtime=LocalRuntime(env))

    assert (trace.reward, trace.status) == (None, "error")
    assert trace.error is not None
    assert trace.error.startswith("[task] ")
    assert "grader exploded" in trace.error


@pytest.mark.parametrize(
    ("template", "when"),
    [("slow_start", "before"), ("slow_agent", "after"), ("slow_grade", "after")],
)
async def test_the_rollout_timeout_ends_the_run_and_stops_the_env(template: str, when: str) -> None:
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

    trace = await rollout(
        HudTask(env="slow", id=template),
        WaitsWhenAsked(),
        runtime=LocalRuntime(env),
        rollout_timeout=2,
    )

    assert (trace.reward, trace.status, trace.error) == (
        None,
        "timeout",
        f"rollout timed out after 2s, {when} the agent started",
    )
    await eventually(lambda: events == ["stopped"])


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
        pending = asyncio.create_task(rollout(wait().at(served.name), Waits()))
        await eventually(lambda: events == ["prompted"])
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        await eventually(lambda: events == ["prompted", "task closed"])


async def test_a_cancelled_run_is_not_graded_when_its_agent_fails_while_stopping() -> None:
    events = []
    env = Environment("graded")

    @env.template()
    async def solve():
        yield "go"
        events.append("graded")
        yield 1.0

    traces = []

    class FailsToCleanUp(Agent):
        async def __call__(self, run: Run) -> None:
            traces.append(run.trace)
            try:
                await asyncio.sleep(30)
            finally:
                raise OSError("could not remove the agent's folder")

    pending = asyncio.create_task(rollout(solve(), FailsToCleanUp(), runtime=LocalRuntime(env)))
    await eventually(lambda: len(traces) == 1)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert (traces[0].status, traces[0].reward, events) == ("cancelled", None, [])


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

    async with serving(env) as served:
        task = HudTask(env="served", id=template).at(served.name)
        trace = await rollout(task, Waits(), rollout_timeout=0.3)

        await eventually(lambda: events == ["task closed"])
    assert trace.status == "timeout"


async def test_the_rollout_timeout_ends_a_run_still_being_provisioned() -> None:
    @asynccontextmanager
    async def never_ready(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        await asyncio.sleep(30)
        async with LocalRuntime(checked())(name, config, **wanted) as runtime:
            yield runtime

    task = HudTask(env="checked", id="check")
    trace = await rollout(task, ScriptedAgent("yes"), runtime=never_ready, rollout_timeout=0.3)

    assert (trace.status, trace.runtime) == ("timeout", None)
    assert trace.error == "rollout timed out after 0.3s, before the agent started"


async def test_the_rollout_timeout_ends_a_run_whose_agent_ignores_its_cancellation() -> None:
    class IgnoresCancellation(Agent):
        async def __call__(self, run: Run) -> None:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(30)
            await asyncio.sleep(3)

    trace = await rollout(
        HudTask(env="checked", id="check"),
        IgnoresCancellation(),
        runtime=LocalRuntime(checked()),
        rollout_timeout=1,
    )

    assert (trace.reward, trace.status, trace.error) == (
        None,
        "timeout",
        "rollout timed out after 1s, after the agent started",
    )


async def test_a_placement_failure_shows_the_notes_its_provider_attached() -> None:
    @asynccontextmanager
    async def fails_to_start(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        error = RuntimeError("env exited")
        error.add_note("env output: no module named sums")
        raise error
        async with LocalRuntime(checked())(name, config, **wanted) as runtime:
            yield runtime

    trace = await rollout(
        HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=fails_to_start
    )

    assert trace.error is not None
    assert "env output: no module named sums" in trace.error


async def test_a_limit_the_placed_runtime_applied_that_does_not_fit_errors_the_run() -> None:
    applied = RuntimeConfig(limits=RuntimeLimits(run_timeout_s=600))

    @asynccontextmanager
    async def limited(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(checked())(name, config, **wanted) as runtime:
            runtime.config = applied
            yield runtime

    trace = await rollout(
        HudTask(env="checked", id="check"),
        ScriptedAgent("yes"),
        runtime=limited,
        agent_timeout=600,
    )

    assert trace.status == "error"
    assert trace.error is not None
    assert "agent timeout (600s)" in trace.error
    assert "limits.run_timeout_s (600s)" in trace.error


async def test_a_rollout_timeout_in_teardown_keeps_the_grade_and_lets_teardown_finish() -> None:
    release = asyncio.Event()
    events = []

    @asynccontextmanager
    async def slow_to_stop(
        name: str, config: RuntimeConfig | None, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        async with LocalRuntime(checked())(name, config, **wanted) as runtime:
            yield runtime
        await release.wait()
        events.append("torn down")

    trace = await rollout(
        HudTask(env="checked", id="check"),
        ScriptedAgent("yes"),
        runtime=slow_to_stop,
        rollout_timeout=2,
    )
    release.set()

    assert (trace.reward, trace.status) == (1.0, "timeout")
    assert trace.error == "rollout timed out after 2s, after the agent started"
    await eventually(lambda: events == ["torn down"])
