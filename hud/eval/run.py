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
from datetime import UTC, datetime
from typing import TYPE_CHECKING, NamedTuple, cast, get_args, get_origin, get_type_hints

from pydantic import ValidationError

from hud.telemetry.exporter import export
from hud.types.agent import Run
from hud.types.capability import Action, Capability
from hud.types.content import PromptMessage, TextContent
from hud.types.task import Setup, Solution, Task
from hud.types.trace import SystemStep, TaskCall, TaskStep, Trace, UserStep
from hud.utils.futures import report_failure
from hud.utils.validation import validation_problems

from .job import job_enter, reporting

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from typing_extensions import TypeIs

    from hud.types.agent import Agent
    from hud.types.runtime import Provider, Runtime, RuntimeConfig, SessionFiles

logger = logging.getLogger("hud.eval.run")


def timed[TaskT: Task](
    task: TaskT, agent_timeout: float | None, rollout_timeout: float | None
) -> TaskT:
    """``task`` with ``agent_timeout`` when it has none; it must fit ``rollout_timeout``."""
    for name, value in (("agent_timeout", agent_timeout), ("rollout_timeout", rollout_timeout)):
        if value is not None and not 0 < value < math.inf:
            raise ValueError(f"{name} must be a finite number greater than 0, got {value:g}")
    if task.timeout is None and agent_timeout is not None:
        task = task.model_copy(update={"timeout": agent_timeout})
    if task.timeout and rollout_timeout and task.timeout >= rollout_timeout:
        raise ValueError(
            f"task {task.slug!r}: agent timeout ({task.timeout:g}s) must be less than "
            f"rollout_timeout ({rollout_timeout:g}s)"
        )
    return task


def _check_limits(
    role: str,
    config: RuntimeConfig | None,
    *,
    agent_timeout: float | None,
    rollout_timeout: float | None,
) -> None:
    limits = config.limits if config is not None else None
    if limits is None:
        return
    run_timeout = limits.run_timeout_s
    if agent_timeout is not None and run_timeout is not None and agent_timeout >= run_timeout:
        raise ValueError(
            f"agent timeout ({agent_timeout:g}s) must be less than the {role} runtime's "
            f"runtime_config.limits.run_timeout_s ({run_timeout}s)"
        )
    if rollout_timeout is None:
        return
    for name, value in limits.model_dump(exclude_unset=True).items():
        if value is not None and value >= rollout_timeout:
            raise ValueError(
                f"{role} runtime_config.limits.{name} ({value}s) must be less than "
                f"rollout_timeout ({rollout_timeout:g}s)"
            )


@contextlib.asynccontextmanager
async def _placed(runtime: Provider, task: Task) -> AsyncGenerator[Runtime]:
    stack = contextlib.AsyncExitStack()
    try:
        yield await stack.enter_async_context(runtime(task))
    finally:
        teardown = asyncio.create_task(stack.aclose())
        try:
            await asyncio.shield(teardown)
        except asyncio.CancelledError:
            teardown.add_done_callback(report_failure)
            raise


class Configured[TaskT: Task](NamedTuple):
    agent: Agent
    task: TaskT


def configured[TaskT: Task](agent: Agent, task: TaskT) -> Configured[TaskT]:
    """``agent`` with the settings of ``task``, and the rest of ``task`` as ``agent`` reads it."""
    wanted = next(filter(_is_solution, _parameters(agent).values()), None)
    if wanted is not None:
        owner = type(agent).__name__
        if task.solution is None:
            raise ValueError(f"{owner} carries out a task's solution; task {task.slug!r} has none")
        try:
            solution = wanted.model_validate_json(task.solution.model_dump_json())
        except ValidationError as exc:
            raise ValueError(
                f"{owner} cannot carry out task {task.slug!r}'s solution: "
                f"{validation_problems(exc)}"
            ) from exc
        task = task.model_copy(update={"solution": solution})
    if task.agent_config is None:
        return Configured(agent, task)
    try:
        config = agent.config.with_overrides(task.agent_config)
    except ValueError as exc:
        raise ValueError(f"task {task.slug!r} sets agent_config: {exc}") from exc
    agent = copy.copy(agent)
    agent.config = config
    return Configured(agent, task.model_copy(update={"agent_config": None}))


def _is_solution(hint: object) -> TypeIs[type[Solution]]:
    return isinstance(hint, type) and issubclass(hint, Solution)


def _is_protocol(hint: object) -> bool:
    return (
        isinstance(hint, type)
        and issubclass(hint, Capability)
        and isinstance(hint.model_fields["protocol"].default, str)
    )


def _parameters(agent: Agent) -> dict[str, object]:
    call = type(agent).__call__
    hints = get_type_hints(call, localns={"Run": Run})
    parameters: dict[str, object] = {}
    for name in list(inspect.signature(call).parameters)[2:]:
        hint = hints.get(name)
        item = get_args(hint)[0] if get_origin(hint) is list else hint
        if not (hint in (str, list[PromptMessage]) or _is_solution(hint) or _is_protocol(item)):
            raise TypeError(
                f"{type(agent).__name__}.__call__: {name!r} is {hint!r}; a parameter takes str, "
                "list[PromptMessage], Solution, or a protocol's capability class, such as SSH or "
                "list[SSH]"
            )
        parameters[name] = hint
    return parameters


def _capability(setup: Setup, protocol: str, name: str | None, needs: str) -> Capability:
    matches = [c for c in setup.capabilities if c.protocol == protocol and name in (None, c.name)]
    if len(matches) != 1:
        published = ", ".join(f"{c.name} ({c.protocol})" for c in setup.capabilities)
        raise ValueError(f"{needs}; the environment publishes {published or 'nothing'}")
    return matches[0]


def _call_arguments(agent: Agent, task: Task, setup: Setup) -> dict[str, object]:
    owner = type(agent).__name__
    arguments: dict[str, object] = {}
    for name, hint in _parameters(agent).items():
        if hint == list[PromptMessage]:
            arguments[name] = setup.prompt
        elif task.solution is not None and _is_solution(hint):
            actions: list[Action] = []
            for index, action in enumerate(task.solution.actions, start=1):
                protocol, wanted = action.protocol, action.capability
                named = f" named {wanted!r}" if wanted else ""
                needs = f"solution action {index} needs exactly one {protocol} capability{named}"
                target = _capability(setup, protocol, wanted, needs)
                actions.append(action.model_copy(update={"capability": target.name}))
            arguments[name] = task.solution.model_copy(update={"actions": actions})
        elif hint is str:
            match setup.prompt:
                case [PromptMessage(role="user", content=TextContent(text=text))]:
                    arguments[name] = text
                case _:
                    raise ValueError(
                        f"{owner} takes a prompt of one user text turn; this task's is not"
                    )
        else:
            many = get_origin(hint) is list
            wanted = cast("type[Capability]", get_args(hint)[0] if many else hint)
            protocol = wanted.model_fields["protocol"].default
            if many:
                arguments[name] = [
                    wanted.model_validate(c.model_dump())
                    for c in setup.capabilities
                    if c.protocol == protocol
                ]
            else:
                needs = f"{owner} needs exactly one {protocol} capability for {name!r}"
                found = _capability(setup, protocol, None, needs)
                arguments[name] = wanted.model_validate(found.model_dump())
    return arguments


def _session_files(runtime: Runtime) -> SessionFiles:
    if runtime.sessions is None:
        raise ValueError(
            f"{runtime.url} cannot move the actor's session files to a separate verifier: place "
            "both with DockerRuntime or ModalRuntime, or drop the verifier's runtime_config"
        )
    return runtime.sessions


async def rollout(
    task: Task,
    agent: Agent,
    *,
    runtime: Provider,
    job_id: str | None = None,
    group_id: str | None = None,
    trace_id: str | None = None,
    agent_timeout: float | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    """Run ``task`` once with ``agent`` on the runtime ``runtime`` provides; return its trace."""
    agent, task = configured(agent, task)
    task = timed(task, agent_timeout, rollout_timeout)
    if job_id is None:
        job_id = uuid.uuid4().hex
        await job_enter(job_id, name=task.slug, group=1)
    trace_id = trace_id or uuid.uuid4().hex
    trace = Trace(
        trace_id=trace_id,
        job_id=job_id,
        group_id=group_id,
        slug=task.slug,
        agent=agent.dump(),
    )
    run = Run(trace, functools.partial(export, trace_id))
    verifier = task.verifier
    separate = verifier if verifier and verifier.runtime_config is not None else None
    run_id = secrets.token_urlsafe(16)
    phase = "provisioning"

    async def run_task() -> None:
        nonlocal phase
        archive = None
        async with contextlib.AsyncExitStack() as snapshot:
            async with _placed(runtime, task) as actor:
                trace.runtime = actor.url
                _check_limits(
                    "actor",
                    actor.config,
                    agent_timeout=task.timeout,
                    rollout_timeout=rollout_timeout,
                )
                if separate is not None:
                    _session_files(actor)
                phase = "starting task"
                async with task.session(actor, run_id) as session:
                    started_at = datetime.now(UTC)
                    async with task.setup(session, observe=run.export) as setup:
                        call = TaskCall(
                            phase="setup",
                            name=task.slug,
                            arguments=task.model_dump(
                                mode="json",
                                include=set(type(task).model_fields) - set(Task.model_fields),
                            ),
                            result=setup.model_dump(
                                mode="json",
                                include={
                                    "prompt": True,
                                    "capabilities": {
                                        "__all__": {"name", "protocol", "observations"}
                                    },
                                },
                            ),
                        )
                        run.record(TaskStep(task_call=call, started_at=started_at))
                        run.record(UserStep(messages=setup.prompt))
                        arguments = _call_arguments(agent, task, setup)
                        phase = "agent loop"
                        deadline = asyncio.timeout(task.timeout)
                        try:
                            async with deadline:
                                await agent(run, **arguments)
                        except Exception as exc:
                            if isinstance(exc, TimeoutError) and deadline.expired():
                                detail = f"agent timed out after {task.timeout:g}s"
                                logger.warning(detail)
                                trace.status = "timeout"
                                run.record(SystemStep(error=detail))
                            else:
                                logger.warning("rollout failed (%s)", phase, exc_info=True)
                                _fail(run, phase, exc)
                    phase = "grading"
                    await _grade(run, session, task, phase)
                    if verifier is not None:
                        trace.grade = None
                        if separate is None:
                            phase = "verifying"
                            await _grade(run, session, verifier, phase)
                if separate is not None:
                    phase = "snapshotting actor"
                    archive = await snapshot.enter_async_context(
                        _session_files(actor).snapshot(run_id)
                    )
                phase = "actor cleanup"
            if separate is not None:
                phase = "provisioning verifier"
                async with _placed(runtime, separate) as placed:
                    _check_limits(
                        "verifier",
                        placed.config,
                        agent_timeout=None,
                        rollout_timeout=rollout_timeout,
                    )
                    async with separate.session(placed, run_id) as session:
                        if archive is not None:
                            await _session_files(placed).restore(run_id, archive)
                        phase = "verifying"
                        await _grade(run, session, separate, phase)
                    phase = "cleanup"

    async with reporting(trace):
        driver = asyncio.create_task(run_task())
        try:
            await asyncio.wait({driver}, timeout=rollout_timeout)
        except asyncio.CancelledError:
            driver.cancel()
            driver.add_done_callback(report_failure)
            if not trace.steps:
                run.record(SystemStep(error=f"[{phase}] cancelled"))
            trace.status = "cancelled"
            raise
        if not driver.done():
            driver.cancel()
            driver.add_done_callback(report_failure)
            detail = f"rollout timed out after {rollout_timeout:g}s during {phase}"
            logger.warning(detail)
            trace.status = "timeout"
            run.record(SystemStep(error=detail))
        elif (exc := driver.exception()) is not None:
            logger.warning("rollout failed (%s)", phase, exc_info=exc)
            _fail(run, phase, exc)
    return trace


async def _grade(run: Run, session: object, task: Task, phase: str) -> None:
    trace = run.trace
    started_at = datetime.now(UTC)
    try:
        (grade,) = await task.grade(session, [trace])
    except Exception as exc:
        logger.warning("rollout failed (%s)", phase, exc_info=True)
        _fail(run, phase, exc)
        return
    trace.grade = grade
    call = TaskCall(
        phase="evaluate",
        name=task.slug,
        arguments={"answer": trace.content},
        result=grade.model_dump(mode="json"),
    )
    run.record(TaskStep(task_call=call, started_at=started_at))
    if trace.status is None:
        trace.status = "completed"


def _fail(run: Run, phase: str, exc: BaseException) -> None:
    detail = "".join(traceback.format_exception_only(exc)).strip()
    if run.trace.status != "timeout":
        run.trace.status = "error"
    run.record(SystemStep(error=f"[{phase}] {detail}"))
