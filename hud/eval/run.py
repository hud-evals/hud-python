from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import traceback
import types
import uuid
from datetime import UTC, datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from hud.telemetry.context import (
    get_current_trace_id,
    get_mcp_trace_id,
    set_trace_context,
)
from hud.telemetry.exporter import export
from hud.telemetry.span import normalize_trace_id
from hud.types.capability import Capability
from hud.types.task import Task
from hud.types.trace import (
    Grade,
    Observation,
    PromptMessage,
    Run,
    Step,
    TaskCall,
    TextContent,
    Trace,
)
from hud.utils.futures import report_failure

from .job import job_enter, trace_enter, trace_exit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from hud.agents.base import Agent
    from hud.types.runtime import Provider, RuntimeConfig
    from hud.types.task import EnvironmentSession

logger = logging.getLogger("hud.eval.run")


def validate_rollout_timeouts(
    task: Task, agent: Agent, rollout_timeout: float | None
) -> float | None:
    """Return the agent's timeout; ``ValueError`` when it does not fit ``rollout_timeout``."""
    agent_timeout = agent.config.timeout_seconds
    if task.agent_config is not None:
        agent_timeout = task.agent_config.get("timeout_seconds", agent_timeout)
    if rollout_timeout is None:
        return agent_timeout
    if rollout_timeout <= 0:
        raise ValueError("rollout_timeout must be greater than 0")
    if agent_timeout is not None and agent_timeout >= rollout_timeout:
        raise ValueError(
            f"agent timeout ({agent_timeout:g}s) must be less than "
            f"rollout_timeout ({rollout_timeout:g}s)"
        )
    return agent_timeout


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
    for name in ("startup_timeout_s", "run_timeout_s"):
        value = getattr(limits, name)
        if value is not None and value >= rollout_timeout:
            raise ValueError(
                f"{role} runtime_config.limits.{name} ({value}s) must be less than "
                f"rollout_timeout ({rollout_timeout:g}s)"
            )


def parent_trace(trace_id: str) -> uuid.UUID | None:
    """The ambient trace a rollout of ``trace_id`` runs inside."""
    ambient = get_current_trace_id() or get_mcp_trace_id()
    if ambient is None or normalize_trace_id(ambient) == normalize_trace_id(trace_id):
        return None
    try:
        return uuid.UUID(ambient)
    except ValueError:
        return None


def _export_step(trace_id: str, step: Step[Any]) -> None:
    export(
        trace_id,
        name=f"step.{step.source}",
        schema=step.schema_tag,
        payload=cast("dict[str, JsonValue]", step.model_dump(mode="json", exclude_none=True)),
        started_at=step.started_at,
        ended_at=step.ended_at,
        error=step.error,
    )


def _export_observation(trace_id: str, observation: Observation) -> None:
    export(
        trace_id,
        name=observation.name,
        schema=observation.schema,
        payload=observation.payload,
        started_at=observation.started_at,
    )


def _arguments(
    agent: Agent, prompt: list[PromptMessage], capabilities: Sequence[Capability]
) -> dict[str, Any]:
    name = type(agent).__name__
    hints = get_type_hints(type(agent).__call__, localns={"Run": Run})
    published = ", ".join(f"{c.name} ({c.protocol})" for c in capabilities) or "nothing"
    arguments: dict[str, Any] = {}
    for parameter in list(inspect.signature(type(agent).__call__).parameters)[2:]:
        hint = hints[parameter]
        if hint is str:
            match prompt:
                case [PromptMessage(role="user", content=TextContent(text=text))]:
                    arguments[parameter] = text
                    continue
            turns = ", ".join(f"{m.role} {m.content.type}" for m in prompt) or "empty"
            raise ValueError(f"{name} takes one user text turn; the task's prompt is {turns}")
        if hint == list[PromptMessage]:
            arguments[parameter] = prompt
            continue
        many = get_origin(hint) is list
        optional = get_origin(hint) in (Union, types.UnionType) and type(None) in get_args(hint)
        inner = get_args(hint) if many or optional else (hint,)
        (kind,) = [arg for arg in inner if arg is not type(None)]
        if get_origin(kind) is not Capability:
            raise TypeError(
                f"{name}.__call__: {parameter!r} is {hint!r}; a parameter takes str, "
                "list[PromptMessage], Capability[Client], Capability[Client] | None "
                "or list[Capability[Client]]"
            )
        protocol = get_args(kind)[0].protocol
        matches = [capability for capability in capabilities if capability.protocol == protocol]
        if many:
            arguments[parameter] = matches
        elif len(matches) == 1 or (optional and not matches):
            arguments[parameter] = matches[0] if matches else None
        else:
            wanted = "at most one" if optional else "exactly one"
            raise ValueError(
                f"{name} needs {wanted} {protocol} capability for {parameter!r}; "
                f"the environment publishes {published}"
            )
    return arguments


async def rollout(
    task: Task,
    agent: Agent,
    *,
    runtime: Provider,
    job_id: str | None = None,
    group_id: str | None = None,
    trace_id: str | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    """Run ``task`` once with ``agent`` on the runtime ``runtime`` provides; return its trace."""
    agent_timeout = validate_rollout_timeouts(task, agent, rollout_timeout)
    if job_id is None:
        job_id = uuid.uuid4().hex
        await job_enter(job_id, name=task.slug, group=1)
    trace = Trace(
        trace_id=trace_id or uuid.uuid4().hex, job_id=job_id, group_id=group_id, slug=task.slug
    )
    assert trace.trace_id is not None
    run = Run(trace, functools.partial(_export_step, trace.trace_id))
    observe = functools.partial(_export_observation, trace.trace_id)
    parent = parent_trace(trace.trace_id)
    parent_trace_id = parent.hex if parent is not None else None
    agent_model = agent.config.model
    report = functools.partial(
        trace_exit,
        trace,
        model=agent_model,
        parent_trace_id=parent_trace_id,
        started_at=datetime.now(UTC),
    )
    verifier = task.verifier
    separate = verifier is not None and verifier.runtime_config is not None
    phase = "provisioning"
    task_started = False
    abandoned = False

    async def body() -> None:
        nonlocal phase, task_started
        actor = contextlib.AsyncExitStack()
        snapshot = contextlib.AsyncExitStack()
        try:
            actor_runtime = await actor.enter_async_context(runtime(task))
            trace.runtime = actor_runtime.url
            _check_limits(
                "actor",
                actor_runtime.config,
                agent_timeout=agent_timeout,
                rollout_timeout=rollout_timeout,
            )
            if separate and not actor_runtime.transports_sessions:
                raise ValueError(
                    f"{type(actor_runtime).__name__} cannot move the actor's session to a "
                    "separate verifier: place with DockerRuntime or ModalRuntime, or drop "
                    "the verifier's runtime_config"
                )
            phase = "starting task"
            async with type(task).session(actor_runtime) as session:
                started_at = datetime.now(UTC)
                async with session.setup(task, observe=observe) as setup:
                    recorded = setup.model_dump(mode="json")
                    for capability in recorded["capabilities"]:
                        del capability["params"]
                    call = TaskCall(
                        phase="setup",
                        name=task.slug,
                        arguments=task.model_dump(
                            mode="json",
                            include=set(type(task).model_fields) - set(Task.model_fields),
                        ),
                        result=recorded,
                    )
                    run.record(Step(source="task", task_call=call, started_at=started_at))
                    run.record(Step(source="user", messages=setup.prompt))
                    arguments = _arguments(agent, setup.prompt, setup.capabilities)
                    task_started = True
                    phase = "agent loop"
                    deadline = asyncio.timeout(agent_timeout)
                    try:
                        async with deadline:
                            await agent(run, **arguments)
                    except Exception as exc:
                        if isinstance(exc, TimeoutError) and deadline.expired():
                            logger.warning("agent timed out after %gs", agent_timeout)
                            trace.status = "timeout"
                            run.record(
                                Step(
                                    source="system",
                                    error=f"agent timed out after {agent_timeout:g}s",
                                )
                            )
                        else:
                            logger.warning("rollout failed (%s)", phase, exc_info=True)
                            _record_failure(run, phase, exc)
                phase = "grading"
                await _grade(run, session, task, phase)
                if verifier is not None:
                    trace.grade = Grade.ungraded()
                if verifier is not None and not separate:
                    phase = "verifying"
                    await _grade(run, session, verifier, phase)
            if verifier is None or not separate:
                phase = "actor cleanup"
                await _close_shielded(actor)
                return
            phase = "snapshotting actor"
            archive = await snapshot.enter_async_context(actor_runtime.snapshot_session(session.id))
            phase = "actor cleanup"
            await _close_shielded(actor)
            if abandoned:
                return
            phase = "provisioning verifier"
            async with runtime(verifier) as verifier_runtime:
                _check_limits(
                    "verifier",
                    verifier_runtime.config,
                    agent_timeout=None,
                    rollout_timeout=rollout_timeout,
                )
                async with type(verifier).session(verifier_runtime) as verifier_session:
                    if archive is not None:
                        await verifier_runtime.restore_session(verifier_session.id, archive)
                    phase = "verifying"
                    await _grade(run, verifier_session, verifier, phase)
                    phase = "cleanup"
        finally:
            await _close_shielded(actor)
            await snapshot.aclose()

    with set_trace_context(trace.trace_id, parent_trace_id=parent_trace_id):
        await trace_enter(
            trace.trace_id,
            job_id=job_id,
            group_id=group_id,
            task_slug=task.slug,
            model=agent_model,
            parent_trace_id=parent_trace_id,
        )
        driver = asyncio.create_task(body())
        try:
            # Unlike awaiting it, asyncio.wait leaves the driver running if this is cancelled.
            done, _ = await asyncio.wait({driver}, timeout=rollout_timeout)
        except asyncio.CancelledError:
            abandoned = True
            if phase not in {"actor cleanup", "cleanup"}:
                driver.cancel()
            driver.add_done_callback(report_failure)
            if not task_started:
                run.record(Step(source="system", error=f"[{phase}] cancelled"))
            trace.status = "cancelled"
            # The platform still closes the trace; a hung report must not hold the cancel.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(report(), timeout=5.0)
            raise
        if done:
            if (exc := driver.exception()) is not None:
                logger.warning("rollout failed (%s)", phase, exc_info=exc)
                _record_failure(run, phase, exc)
        else:
            abandoned = True
            detail = f"rollout timed out after {rollout_timeout:g}s during {phase}"
            logger.warning(detail)
            if phase not in {"actor cleanup", "cleanup"}:
                driver.cancel()
            driver.add_done_callback(report_failure)
            trace.status = "timeout"
            run.record(Step(source="system", error=detail))
        await report()
    return trace


async def _grade(run: Run, session: EnvironmentSession[Task], task: Task, phase: str) -> None:
    trace = run.trace
    started_at = datetime.now(UTC)
    try:
        (grade,) = await session.grade(task, [trace])
    except Exception as exc:
        logger.warning("rollout failed (%s)", phase, exc_info=True)
        _record_failure(run, phase, exc)
        return
    trace.grade = grade
    call = TaskCall(
        phase="evaluate",
        name=task.slug,
        arguments={"answer": trace.content},
        result=grade.model_dump(mode="json"),
    )
    run.record(
        Step(
            source="task",
            task_call=call,
            started_at=started_at,
            error=grade.content if grade.is_error else None,
        )
    )
    if trace.status is None:
        trace.status = "completed"


def _record_failure(run: Run, phase: str, exc: BaseException) -> None:
    detail = "".join(traceback.format_exception_only(exc)).strip()
    if run.trace.status != "timeout":
        run.trace.status = "error"
    run.record(Step(source="system", error=f"[{phase}] {detail}"))


async def _close_shielded(stack: contextlib.AsyncExitStack) -> None:
    cleanup = asyncio.create_task(stack.aclose())
    try:
        await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        cleanup.add_done_callback(report_failure)
        raise
