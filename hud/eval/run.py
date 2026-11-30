"""The live handle an agent drives, and the rollout that grades it into a trace."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import traceback
import types
import uuid
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from hud.agents.types import AgentConfig
from hud.capabilities.base import Capability
from hud.environment.client import connect
from hud.graders.base import Grade
from hud.settings import settings
from hud.telemetry.context import (
    get_current_trace_id,
    get_mcp_trace_id,
    set_trace_context,
)
from hud.telemetry.exporter import export
from hud.telemetry.span import normalize_trace_id
from hud.types import Observation, PromptMessage, Step, TaskCall, TextContent, Trace
from hud.utils.time import now_iso

from .job import job_enter, trace_enter, trace_exit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.agents.base import Agent
    from hud.environment.env import Setup
    from hud.runtime.core import Provider, RuntimeConfig
    from hud.utils.serialization import JsonObject

    from .task import Task

logger = logging.getLogger("hud.eval.run")


class EnvironmentSession(Protocol):
    """One live environment as the engine drives it: each format's session maps running
    and grading onto that format's own operations.

    ``setup`` begins a run and yields its ``Setup``, capabilities at the addresses this
    process reaches them; leaving the block ends the agent's access. ``grade`` returns one
    grade per rollout, in order, and needs no setup before it. Within ``setup``, a session
    that records the run, such as a tracked workspace's diffs, hands each record to
    ``observe``. Closing the session cancels any task it holds.
    """

    def setup(
        self,
        task_id: str,
        args: dict[str, Any],
        *,
        observe: Callable[[Observation], None] | None = None,
    ) -> AbstractAsyncContextManager[Setup]: ...

    async def grade(
        self, task_id: str, args: dict[str, Any], rollouts: Sequence[Trace]
    ) -> list[Grade]: ...


def validate_rollout_timeouts(
    task: Task, agent: Agent, rollout_timeout: float | None
) -> float | None:
    """Check the agent's timeout against ``rollout_timeout`` and return the agent's timeout.

    Runtime limits are checked once placement reports the config it applied.
    """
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
    """Raise naming the first limit of the ``role`` runtime's applied ``config`` that does
    not fit the agent's timeout or ``rollout_timeout``."""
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
    """The ambient trace a rollout of ``trace_id`` runs inside.

    ``None`` when there is no ambient trace, it is ``trace_id`` itself, or it is not
    a UUID (the platform keys traces by UUID).
    """
    ambient = get_current_trace_id() or get_mcp_trace_id()
    if ambient is None or normalize_trace_id(ambient) == normalize_trace_id(trace_id):
        return None
    try:
        return uuid.UUID(ambient)
    except ValueError:
        return None


def export_step(trace_id: str, step: Step[Any]) -> None:
    """Export ``step`` as a span of the trace ``trace_id``, for steps recorded outside a run."""
    export(
        trace_id,
        name=f"step.{step.source}",
        schema=step.schema_tag,
        payload=cast("JsonObject", step.model_dump(mode="json", exclude_none=True)),
        started_at=step.started_at,
        ended_at=step.ended_at,
        error=step.error,
    )


def _traced() -> bool:
    """Whether a trace is recorded anywhere: a local file or the platform."""
    return settings.trace_dir is not None or settings.reporting_enabled


def _export_observation(trace_id: str, observation: Observation) -> None:
    export(
        trace_id,
        name=observation.name,
        schema=observation.schema,
        payload=observation.payload,
        started_at=observation.started_at,
    )


def _record(trace: Trace, step: Step) -> None:
    trace.record(step)
    if trace.trace_id is not None:
        export_step(trace.trace_id, step)


@dataclass
class Run:
    """What an agent sees of one task besides the arguments its ``__call__`` declares: the
    trace it writes.

    The parameters after ``run`` are the agent's contract: a ``str`` takes the task's one
    user text turn and a ``list[PromptMessage]`` its turns; a ``Capability[Client]`` takes
    the one capability that client speaks, ``Capability[Client] | None`` at most one, and
    ``list[Capability[Client]]`` all of them. The rollout supplies them before the agent
    runs and refuses a task that cannot.
    """

    trace: Trace

    def record(self, step: Step) -> None:
        """Append ``step`` to the trace and export it under the trace's id.

        A run whose trace has no id records in memory only.
        """
        _record(self.trace, step)


def _arguments(
    agent: Agent, prompt: list[PromptMessage], capabilities: Sequence[Capability]
) -> dict[str, Any]:
    """What ``agent``'s ``__call__`` declares after ``run``, from the task's prompt and
    capabilities; raises ``ValueError`` naming what the task cannot supply."""
    name = type(agent).__name__
    # The rollout's own Run, so an agent module may import it for type checking only.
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
    """Run ``task`` with ``agent`` on ``runtime``, grade the run, and return the trace.

    The task's verifier, when it has one, grades the run in place of the task. Failures
    come back on the trace instead of raising, as an error step naming the phase they hit;
    a failure after the task started keeps the partial trace and still grades it.
    ``rollout_timeout`` bounds everything through grading: on expiry the rollout returns
    and the env's task is cancelled, while teardown finishes in the background.
    """
    agent_timeout = validate_rollout_timeouts(task, agent, rollout_timeout)
    if job_id is None:  # every trace reports under a job; a lone rollout is a job of one
        job_id = uuid.uuid4().hex
        await job_enter(job_id, name=task.id, group=1)
    trace = Trace(
        trace_id=trace_id or uuid.uuid4().hex, job_id=job_id, group_id=group_id, slug=task.slug
    )
    assert trace.trace_id is not None
    # Where the session's records of the run go: its trace, when that is recorded anywhere.
    observe = functools.partial(_export_observation, trace.trace_id) if _traced() else None
    parent = parent_trace(trace.trace_id)
    parent_trace_id = parent.hex if parent is not None else None
    config = getattr(agent, "config", None)
    agent_model = config.model if isinstance(config, AgentConfig) else None
    report = functools.partial(
        trace_exit,
        trace,
        model=agent_model,
        parent_trace_id=parent_trace_id,
        started_at=now_iso(),
    )
    verifier = task.verifier
    # What the deadline reads of the body: where it is, and whether the agent's task began.
    phase = "provisioning"
    live = False
    abandoned = False

    async def body() -> None:
        nonlocal phase, live
        actor = contextlib.AsyncExitStack()
        snapshot = contextlib.AsyncExitStack()
        try:
            addr = await actor.enter_async_context(runtime(task))
            trace.runtime = addr.url
            _check_limits(
                "actor",
                addr.config,
                agent_timeout=agent_timeout,
                rollout_timeout=rollout_timeout,
            )
            shares = verifier is not None and (
                task.shares_verifier_runtime
                or (verifier.env == task.env and not addr.transports_sessions)
            )
            if shares and not task.shares_verifier_runtime:
                logger.warning(
                    "verifier runtime_config ignored: %s cannot transport the actor's "
                    "session, so the verifier runs beside the actor",
                    type(addr).__name__,
                )
            phase = "starting task"
            async with connect(addr) as session:
                started_at = now_iso()
                async with session.setup(task.id, task.args, observe=observe) as setup:
                    recorded = setup.model_dump(mode="json")
                    for capability in recorded["capabilities"]:
                        # Params carry connection credentials, such as a workspace's SSH
                        # key or an MCP token; a trace never holds them.
                        del capability["params"]
                    call = TaskCall(
                        phase="setup", name=task.id, arguments=task.args, result=recorded
                    )
                    _record(trace, Step(source="task", task_call=call, started_at=started_at))
                    _record(trace, Step(source="user", messages=setup.prompt))
                    arguments = _arguments(agent, setup.prompt, setup.capabilities)
                    run = Run(trace)
                    live = True
                    phase = "agent loop"
                    deadline = asyncio.timeout(agent_timeout)
                    try:
                        async with deadline:
                            await agent(run, **arguments)
                    except Exception as exc:
                        if isinstance(exc, TimeoutError) and deadline.expired():
                            logger.warning("agent timed out after %gs", agent_timeout)
                            trace.status = "error"
                            trace.stop_reason = "timeout"
                            run.record(
                                Step(
                                    source="system",
                                    error=f"agent timed out after {agent_timeout:g}s",
                                )
                            )
                        else:
                            logger.warning("rollout failed (%s)", phase, exc_info=True)
                            _record_failure(trace, phase, exc)
                phase = "grading"
                await _grade(trace, session, task.id, task.args, phase)
                if verifier is not None:
                    # The verifier's grade is the run's; no task grade survives its failure.
                    trace.grade = Grade.ungraded()
                if shares:
                    phase = "verifying"
                    await _grade(trace, session, verifier.id, verifier.args, phase)
            if verifier is None or shares:
                phase = "actor cleanup"
                await _close_shielded(actor)
                return
            phase = "snapshotting actor"
            archive = await snapshot.enter_async_context(addr.snapshot_session(session.session_id))
            phase = "actor cleanup"
            await _close_shielded(actor)
            if abandoned:
                return
            phase = "provisioning verifier"
            async with runtime(verifier) as verifier_addr:
                _check_limits(
                    "verifier",
                    verifier_addr.config,
                    agent_timeout=None,
                    rollout_timeout=rollout_timeout,
                )
                async with connect(verifier_addr) as verifier_session:
                    if archive is not None:
                        await verifier_addr.restore_session(verifier_session.session_id, archive)
                    phase = "verifying"
                    await _grade(trace, verifier_session, verifier.id, verifier.args, phase)
                    phase = "cleanup"
        finally:
            # Closes the actor's placement when the body failed before it did.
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
        # The body runs as its own task so the rollout returns at its deadline while
        # teardown finishes in the background.
        driver = asyncio.create_task(body())
        try:
            # Unlike awaiting it, asyncio.wait leaves the driver running if this is cancelled.
            done, _ = await asyncio.wait({driver}, timeout=rollout_timeout)
        except asyncio.CancelledError:
            abandoned = True
            if phase not in {"actor cleanup", "cleanup"}:
                driver.cancel()
            driver.add_done_callback(_consume_task_result)
            if not live:
                _record(trace, Step(source="system", error=f"[{phase}] cancelled"))
            trace.status = "cancelled"
            # The platform still closes the trace; a hung report must not hold the cancel.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(report(), timeout=5.0)
            raise
        if done:
            if (exc := driver.exception()) is not None:
                logger.warning("rollout failed (%s)", phase, exc_info=exc)
                _record_failure(trace, phase, exc)
        else:
            abandoned = True
            detail = f"rollout timed out after {rollout_timeout:g}s during {phase}"
            logger.warning(detail)
            # Set before the cancel lands, so the run reads as timed out rather than cancelled.
            trace.stop_reason = "timeout"
            if phase not in {"actor cleanup", "cleanup"}:
                driver.cancel()
            driver.add_done_callback(_consume_task_result)
            trace.status = "error"
            _record(trace, Step(source="system", error=detail))
        await report()
    return trace


async def _grade(
    trace: Trace, session: EnvironmentSession, task_id: str, args: dict[str, Any], phase: str
) -> None:
    """Grade the run on ``trace`` with ``task_id`` on ``session`` and record it; a failure
    is recorded under ``phase`` and leaves the run ungraded."""
    started_at = now_iso()
    try:
        (grade,) = await session.grade(task_id, args, [trace])
    except Exception as exc:
        logger.warning("rollout failed (%s)", phase, exc_info=True)
        _record_failure(trace, phase, exc)
        return
    trace.grade = grade
    # What the trace view shows for the grade call: the answer it graded, as on released SDKs.
    call = TaskCall(
        phase="evaluate",
        name=task_id,
        arguments={"answer": trace.content},
        result=grade.model_dump(mode="json"),
    )
    _record(
        trace,
        Step(
            source="task",
            task_call=call,
            started_at=started_at,
            error=grade.content if grade.is_error else None,
        ),
    )
    if trace.status is None:
        trace.status = "completed"


def _record_failure(trace: Trace, phase: str, exc: BaseException) -> None:
    """Error ``trace`` with ``exc``, recorded under the phase it interrupted; the caller
    logs its traceback."""
    # Unlike str(exc), this keeps the __notes__ providers attach (e.g. env output).
    detail = "".join(traceback.format_exception_only(exc)).strip()
    trace.status = "error"
    _record(trace, Step(source="system", error=f"[{phase}] {detail}"))


async def _close_shielded(stack: contextlib.AsyncExitStack) -> None:
    """Close ``stack`` to the end even if the caller is cancelled while it closes."""
    cleanup = asyncio.create_task(stack.aclose())
    cleanup.add_done_callback(_consume_task_result)
    await asyncio.shield(cleanup)


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    with contextlib.suppress(asyncio.CancelledError, Exception):
        task.result()
