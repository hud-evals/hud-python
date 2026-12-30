from __future__ import annotations

import asyncio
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

from hud.telemetry.exporter import export
from hud.types.agent import Run
from hud.types.capability import Capability
from hud.types.content import PromptMessage, TextContent
from hud.types.task import Solution, Task
from hud.types.trace import SystemStep, TaskCall, TaskStep, Trace, UserStep
from hud.utils.futures import report_failure, settle, uninterrupted

from .job import job_enter, reporting

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.agent import Agent
    from hud.types.capability import Action
    from hud.types.runtime import Provider, Runtime, RuntimeConfig
    from hud.types.task import Setup

logger = logging.getLogger("hud.eval.run")


class _Parameter(NamedTuple):
    name: str
    kind: type
    many: bool


def parameters(agent: Agent, task: Task) -> list[_Parameter]:
    """What ``agent`` takes; what ``task`` cannot supply is refused before anything is placed."""
    call = type(agent).__call__
    hints = get_type_hints(call, localns={"Run": Run})
    wanted: list[_Parameter] = []
    for name in list(inspect.signature(call).parameters)[2:]:
        hint = hints.get(name)
        many = get_origin(hint) is list
        kind = get_args(hint)[0] if many else hint
        if not isinstance(kind, type) or not (
            (kind, many) in ((str, False), (PromptMessage, True))
            or (issubclass(kind, Solution) and not many)
            or (issubclass(kind, Capability) and kind is not Capability)
        ):
            raise TypeError(
                f"{type(agent).__name__}.__call__: {name!r} is {hint!r}; a parameter takes str, "
                "list[PromptMessage], Solution, or a protocol's capability class, such as SSH or "
                "list[SSH]"
            )
        if issubclass(kind, Solution) and task.solution is None:
            raise ValueError(
                f"{type(agent).__name__} carries out a task's solution; task {task.slug!r} has none"
            )
        wanted.append(_Parameter(name, kind, many))
    return wanted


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
                        kind.model_validate(capability.model_dump())
                        for capability in setup.capabilities
                        if capability.protocol == protocol
                    ]
                else:
                    only = _published(setup, protocol)
                    arguments[name] = kind.model_validate(only.model_dump())
        except ValueError as exc:
            raise ValueError(f"{type(agent).__name__} cannot take {name!r}: {exc}") from exc
    return arguments


async def rollout(
    task: Task,
    agent: Agent,
    *,
    runtime: Provider | None = None,
    job_id: str | None = None,
    group_id: str | None = None,
    trace_id: str | None = None,
    agent_timeout: float | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    """Run ``task`` once with ``agent``, on runtimes of ``runtime``; return its trace."""
    for name, seconds in (("agent_timeout", agent_timeout), ("rollout_timeout", rollout_timeout)):
        if seconds is not None and not 0 < seconds < math.inf:
            raise ValueError(f"{name} must be a finite number above 0, got {seconds:g}")
    wanted = parameters(agent, task)
    if task.agent_config is not None:
        agent = copy.copy(agent)
        agent.config = agent.config.with_overrides(task.agent_config)
    task = task.model_copy(update={"timeout": task.timeout or agent_timeout})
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
    async with reporting(trace):
        working = asyncio.create_task(_work(run, task, agent, wanted, runtime))
        try:
            await asyncio.wait({working}, timeout=rollout_timeout)
        except asyncio.CancelledError:
            if not trace.steps:
                run.record(SystemStep(error="cancelled before the agent started"))
            trace.status = "cancelled"
            working.cancel()
            await settle([working])
            raise
        if not working.done():
            when = "after" if trace.steps else "before"
            detail = f"rollout timed out after {rollout_timeout:g}s, {when} the agent started"
            logger.warning(detail)
            trace.status = "timeout"
            run.record(SystemStep(error=detail))
            working.cancel()
            working.add_done_callback(report_failure)
        elif (exc := working.exception()) is not None:
            logger.warning("rollout failed (task)", exc_info=exc)
            _fail(run, "task", exc)
    return trace


async def _work(
    run: Run, task: Task, agent: Agent, wanted: list[_Parameter], runtime: Provider | None
) -> None:
    trace = run.trace
    place = functools.partial(_place, runtime)
    async with task.session(place, secrets.token_urlsafe(16)) as session:
        started_at = datetime.now(UTC)
        async with task.setup(session, observe=run.export) as setup:
            trace.runtime = setup.runtime
            limit = setup.limits.run_timeout_s if setup.limits else None
            if limit is not None and task.timeout is not None and task.timeout >= limit:
                raise ValueError(
                    f"agent timeout ({task.timeout:g}s) must be less than the runtime's "
                    f"limits.run_timeout_s ({limit}s)"
                )
            call = TaskCall(
                phase="setup",
                name=task.slug,
                arguments=setup.arguments,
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
            arguments = _arguments(agent, wanted, setup, task.solution)
            deadline = asyncio.timeout(task.timeout)
            working = cast("asyncio.Task[None]", asyncio.current_task())
            try:
                try:
                    async with deadline:
                        await agent(run, **arguments)
                finally:
                    if working.cancelling():
                        raise asyncio.CancelledError
            except Exception as exc:
                if isinstance(exc, TimeoutError) and deadline.expired():
                    detail = f"agent timed out after {task.timeout:g}s"
                    logger.warning(detail)
                    trace.status = "timeout"
                    run.record(SystemStep(error=detail))
                else:
                    logger.warning("rollout failed (agent)", exc_info=True)
                    _fail(run, "agent", exc)
        started_at = datetime.now(UTC)
        (trace.grade,) = await task.grade(session, [trace])
        call = TaskCall(
            phase="evaluate",
            name=task.slug,
            arguments={"answer": trace.content},
            result=trace.grade.model_dump(mode="json"),
        )
        run.record(TaskStep(task_call=call, started_at=started_at))
        trace.status = trace.status or "completed"


def _place(
    runtime: Provider | None,
    name: str,
    config: RuntimeConfig | None,
    /,
    *,
    ports: Sequence[int] = (),
    nested: bool = False,
) -> AbstractAsyncContextManager[Runtime]:
    if runtime is None:
        raise ValueError(f"{name!r} needs a runtime, such as runtime=DockerRuntime()")
    return uninterrupted(runtime(name, config, ports=ports, nested=nested))


def _fail(run: Run, whose: str, exc: BaseException) -> None:
    detail = "".join(traceback.format_exception_only(exc)).strip()
    if run.trace.status != "timeout":
        run.trace.status = "error"
    run.record(SystemStep(error=f"[{whose}] {detail}"))
