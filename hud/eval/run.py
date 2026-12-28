from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import logging
import math
import secrets
import traceback
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    get_args,
    get_origin,
    get_type_hints,
)

from hud.telemetry.exporter import export
from hud.types.agent import Run
from hud.types.capability import Capability
from hud.types.content import PromptMessage, TextContent
from hud.types.grade import Grade, SubScore
from hud.types.runtime import Shell, UnsafeFilesError
from hud.types.task import Setup, Solution, Task
from hud.types.trace import SystemStep, TaskCall, TaskStep, Trace, UserStep
from hud.utils.futures import report_failure, settle

from .job import job_enter, reporting

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud.types.agent import Agent
    from hud.types.capability import Action
    from hud.types.runtime import Provider, Runtime

logger = logging.getLogger("hud.eval.run")


class _Parameter(NamedTuple):
    name: str
    kind: type
    many: bool


def agent_for(task: Task, agent: Agent) -> tuple[Agent, list[_Parameter]]:
    """``agent`` with the settings of ``task``, and what it takes; refuses what it cannot do."""
    if task.agent_config is not None:
        agent = copy.copy(agent)
        try:
            agent.config = agent.config.with_overrides(task.agent_config)
        except ValueError as exc:
            raise ValueError(f"task {task.slug!r} sets agent_config: {exc}") from exc
    call = type(agent).__call__
    hints = get_type_hints(call, localns={"Run": Run})
    wanted: list[_Parameter] = []
    for name in list(inspect.signature(call).parameters)[2:]:
        hint = hints.get(name)
        many = get_origin(hint) is list
        kind = get_args(hint)[0] if many else hint
        if not isinstance(kind, type) or not (
            (kind, many) in ((str, False), (PromptMessage, True))
            or kind is Shell
            or (issubclass(kind, Solution) and not many)
            or (issubclass(kind, Capability) and kind is not Capability)
        ):
            raise TypeError(
                f"{type(agent).__name__}.__call__: {name!r} is {hint!r}; a parameter takes str, "
                "list[PromptMessage], Shell or list[Shell], Solution, or a protocol's capability "
                "class, such as SSH or list[SSH]"
            )
        if issubclass(kind, Solution) and task.solution is None:
            raise ValueError(
                f"{type(agent).__name__} carries out a task's solution; task {task.slug!r} has none"
            )
        wanted.append(_Parameter(name, kind, many))
    return agent, wanted


def _published(setup: Setup, protocol: str, name: str | None = None) -> Capability:
    found = [c for c in setup.capabilities if c.protocol == protocol and name in (None, c.name)]
    if len(found) != 1:
        wanted = f"{protocol} capability" + (f" named {name!r}" if name else "")
        published = ", ".join(f"{c.name} ({c.protocol})" for c in setup.capabilities)
        raise ValueError(
            f"expected exactly one {wanted}; the environment publishes {published or 'nothing'}"
        )
    return found[0]


def _arguments(
    agent: Agent, wanted: list[_Parameter], setup: Setup, solution: Solution | None
) -> dict[str, object]:
    arguments: dict[str, object] = {}
    for name, kind, many in wanted:
        try:
            if kind is PromptMessage:
                arguments[name] = setup.prompt
            elif kind is str:
                match setup.prompt:
                    case [PromptMessage(role="user", content=TextContent(text=text))]:
                        arguments[name] = text
                    case _:
                        raise ValueError("the prompt is not one text message from the user")
            elif kind is Shell and many:
                arguments[name] = [] if setup.shell is None else [setup.shell]
            elif kind is Shell:
                if setup.shell is None:
                    raise ValueError("the task gives the agent no shell")
                arguments[name] = setup.shell
            elif solution is not None and issubclass(kind, Solution):
                actions: list[Action] = []
                for action in solution.actions:
                    target = _published(setup, action.protocol, action.capability)
                    actions.append(action.model_copy(update={"capability": target.name}))
                arguments[name] = solution.model_copy(update={"actions": actions})
            elif issubclass(kind, Capability):
                protocol = kind.model_fields["protocol"].default
                if many:
                    arguments[name] = [
                        kind.model_validate(capability, from_attributes=True)
                        for capability in setup.capabilities
                        if capability.protocol == protocol
                    ]
                else:
                    only = _published(setup, protocol)
                    arguments[name] = kind.model_validate(only, from_attributes=True)
        except ValueError as exc:
            raise ValueError(f"{type(agent).__name__} cannot take {name!r}: {exc}") from exc
    return arguments


def in_order(task: Task | Sequence[Task]) -> list[Task]:
    """The tasks of one run, from ``task`` and those after it, or a list of them."""
    if isinstance(task, Sequence):
        if not task:
            raise ValueError("a run needs at least one task")
        first, *later = task
        task = type(first).model_validate({**dict(first), "then": [*first.then, *later]})
    return [task, *task.then]


def _score(tasks: Sequence[Task], grades: Sequence[Grade]) -> Grade | None:
    done = tasks[: len(grades)]
    stopped = any(
        task.min_reward is not None and grade.reward < task.min_reward
        for task, grade in zip(done, grades, strict=True)
    )
    if len(done) < len(tasks) and not stopped:
        return None
    if len(tasks) == 1:
        return grades[0]
    weights = [1 / len(done)] * len(done)
    if tasks[0].reward == "last":
        weights = [0.0] * (len(done) - 1) + [1.0]
    parts = [
        SubScore(
            name=task.slug,
            value=grade.reward,
            weight=weight,
            content=grade.content,
            info=grade.info,
            children=grade.subscores,
        )
        for task, grade, weight in zip(done, grades, weights, strict=True)
    ]
    return Grade(reward=sum(part.value * part.weight for part in parts), subscores=parts)


async def rollout(
    task: Task | Sequence[Task],
    agent: Agent,
    *,
    runtime: Provider | None = None,
    job_id: str | None = None,
    group_id: str | None = None,
    trace_id: str | None = None,
    agent_timeout: float | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    """Run ``task``, or a list of them in order, once with ``agent``; return the run's trace."""
    for name, seconds in (("agent_timeout", agent_timeout), ("rollout_timeout", rollout_timeout)):
        if seconds is not None and not 0 < seconds < math.inf:
            raise ValueError(f"{name} must be a finite number above 0, got {seconds:g}")
    first, *later = [
        each.model_copy(update={"timeout": each.timeout or agent_timeout})
        for each in in_order(task)
    ]
    first = first.model_copy(update={"then": tuple(later)})
    tasks = [first, *later]
    agents = [agent_for(each, agent) for each in tasks]
    trace_id = trace_id or uuid.uuid4().hex
    job = job_id or uuid.uuid4().hex
    trace = Trace(
        trace_id=trace_id,
        job_id=job,
        group_id=group_id,
        slug=first.slug,
        agent=agents[0][0].dump(),
        runtime=first.address,
    )
    run = Run(trace, functools.partial(export, trace_id))
    place = functools.partial(_place, runtime, trace)
    if job_id is None:
        await job_enter(job, name=first.slug, group=1)
    phase = "provisioning"
    grades: list[Grade] = []

    async def run_tasks() -> None:
        nonlocal phase
        apart = [
            verifier.session(place, secrets.token_urlsafe(16))
            if (verifier := each.verifier) and verifier.runtime_config
            else None
            for each in tasks
        ]
        async with first.session(place, secrets.token_urlsafe(16)) as session:
            steps = zip(tasks, agents, apart, strict=True)
            for done, (each, (acting, wanted), verifying) in enumerate(steps, start=1):
                phase = "starting task"
                started_at = datetime.now(UTC)
                async with each.setup(session, observe=run.export) as setup:
                    call = TaskCall(
                        phase="setup",
                        name=each.slug,
                        arguments=each.model_dump(
                            mode="json",
                            include=set(type(each).model_fields) - set(Task.model_fields),
                        ),
                        result=setup.model_dump(
                            mode="json",
                            include={
                                "prompt": True,
                                "capabilities": {"__all__": {"name", "protocol", "observations"}},
                            },
                        ),
                    )
                    run.record(TaskStep(task_call=call, started_at=started_at))
                    run.record(UserStep(messages=setup.prompt))
                    arguments = _arguments(acting, wanted, setup, each.solution)
                    phase = "agent loop"
                    trace.content = None
                    deadline = asyncio.timeout(each.timeout)
                    try:
                        async with deadline:
                            await acting(run, **arguments)
                    except Exception as exc:  # noqa: BLE001
                        if isinstance(exc, TimeoutError) and deadline.expired():
                            detail = f"agent timed out after {each.timeout:g}s"
                            logger.warning(detail)
                            trace.status = "timeout"
                            run.record(SystemStep(error=detail))
                        else:
                            _fail(run, phase, exc)
                phase = "grading"
                await _grade(run, each, session, None, phase, grades)
                if each.verifier is not None:
                    phase = "verifying"
                    await _grade(run, each.verifier, session, verifying, phase, grades)
                if len(grades) < done or _score(tasks, grades) is not None:
                    break
            phase = "cleanup"

    async with reporting(trace):
        driver = asyncio.create_task(run_tasks())
        try:
            await asyncio.wait({driver}, timeout=rollout_timeout)
        except asyncio.CancelledError:
            if not trace.steps:
                run.record(SystemStep(error=f"[{phase}] cancelled"))
            driver.cancel()
            await settle([driver])
            raise
        finally:
            trace.grade = _score(tasks, grades)
        if not driver.done():
            driver.cancel()
            driver.add_done_callback(report_failure)
            detail = f"rollout timed out after {rollout_timeout:g}s during {phase}"
            logger.warning(detail)
            trace.status = "timeout"
            run.record(SystemStep(error=detail))
        elif (exc := driver.exception()) is not None:
            _fail(run, phase, exc)
    return trace


def _place(
    runtime: Provider | None, trace: Trace, task: Task, /
) -> AbstractAsyncContextManager[Runtime]:
    if runtime is None:
        raise ValueError(
            f"{task.slug!r} needs a runtime; pass rollout one, such as DockerRuntime()"
        )
    return _placed(runtime(task), task, trace)


@contextlib.asynccontextmanager
async def _placed(
    opening: AbstractAsyncContextManager[Runtime], task: Task, trace: Trace
) -> AsyncGenerator[Runtime]:
    stack = contextlib.AsyncExitStack()
    try:
        placed = await stack.enter_async_context(opening)
        trace.runtime = trace.runtime or placed.name
        limit = placed.config.limits.run_timeout_s if placed.config.limits else None
        timeout = sum(each.timeout or 0 for each in (task, *task.then))
        if limit is not None and timeout >= limit:
            raise ValueError(
                f"agent timeout ({timeout:g}s) must be less than "
                f"runtime_config.limits.run_timeout_s ({limit}s)"
            )
        ends = asyncio.timeout(limit)
        try:
            async with ends:
                yield placed
        except TimeoutError as exc:
            if ends.expired():
                trace.status = "timeout"
                raise TimeoutError(
                    f"{placed.name} reached runtime_config.limits.run_timeout_s ({limit}s)"
                ) from exc
            raise
    finally:
        teardown = asyncio.create_task(stack.aclose())
        try:
            await asyncio.shield(teardown)
        except asyncio.CancelledError:
            await settle([teardown])
            raise


async def _grade(
    run: Run,
    grader: Task,
    session: object,
    apart: AbstractAsyncContextManager[object] | None,
    phase: str,
    grades: list[Grade],
) -> None:
    started_at = datetime.now(UTC)

    def record(grade: Grade) -> None:
        call = TaskCall(
            phase="evaluate",
            name=grader.slug,
            arguments={"answer": run.trace.content},
            result=grade.model_dump(mode="json"),
        )
        run.record(TaskStep(task_call=call, started_at=started_at))
        if grader.verifier is None:
            grades.append(grade)

    try:
        async with apart or contextlib.nullcontext(session) as own:
            if apart is not None:
                await grader.receive(own, session)
            (grade,) = await grader.grade(own, [run.trace])
            if grade is not None:
                record(grade)
    except UnsafeFilesError as exc:
        record(Grade(reward=0.0, content=str(exc)))
    except Exception as exc:  # noqa: BLE001
        _fail(run, phase, exc)


def _fail(run: Run, phase: str, exc: BaseException) -> None:
    logger.warning("rollout failed (%s)", phase, exc_info=exc)
    failures = exc.exceptions if isinstance(exc, BaseExceptionGroup) else (exc,)
    detail = "; ".join("".join(traceback.format_exception_only(each)).strip() for each in failures)
    if run.trace.status != "timeout":
        run.trace.status = "error"
    run.record(SystemStep(error=f"[{phase}] {detail}"))
