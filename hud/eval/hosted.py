from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any, NotRequired, cast, get_args

from typing_extensions import TypedDict

from hud.agents import AgentType
from hud.telemetry.context import parent_trace
from hud.types.grade import Grade
from hud.types.trace import Step, Trace, TraceStatus
from hud.utils.exceptions import HudException
from hud.utils.platform import PlatformClient

from .platform_row import PlatformRow

if TYPE_CHECKING:
    from hud.environment.task import HudTask
    from hud.runtimes.hosted import HostedRuntime
    from hud.types.agent import Agent

logger = logging.getLogger("hud.eval")

_CANCEL_TIMEOUT_SECONDS = 5.0


class _TraceState(TypedDict):
    status: str
    error: NotRequired[str | None]
    reward: NotRequired[float | None]
    evaluation_result: NotRequired[dict[str, Any] | None]


async def hosted_rollout(
    runtime: HostedRuntime,
    task: HudTask,
    agent: Agent,
    *,
    job_id: str,
    group_id: str | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    """Have the platform run ``task`` once with ``agent``; return the trace it ends with."""
    trace_id = uuid.uuid4()
    trace = Trace(trace_id=trace_id.hex, job_id=job_id, group_id=group_id, slug=task.slug)
    platform = PlatformClient.from_settings()
    try:
        async with asyncio.timeout(rollout_timeout):
            await platform.apost("/rollouts/submit", json=_submission(task, agent, trace))
            state = await _final_state(platform, trace_id, runtime.poll_interval)
        trace.grade = _grade(state)
    except asyncio.CancelledError:
        await _cancel(platform, trace_id)
        raise
    except TimeoutError:
        await _cancel(platform, trace_id)
        detail = f"hosted rollout {trace_id.hex} did not finish within {rollout_timeout:g}s"
        logger.warning(detail)
        trace.status = "timeout"
        trace.record(Step(source="system", error=detail))
    except (HudException, ValueError) as exc:
        logger.warning("hosted rollout failed: %s", exc)
        trace.status = "error"
        trace.record(Step(source="system", error=str(exc)))
    else:
        trace.status = cast("TraceStatus", state["status"])
        trace.runtime = f"hud://trace/{trace_id.hex}"
        if error := state.get("error"):
            trace.record(Step(source="system", error=error))
    return trace


def _submission(task: HudTask, agent: Agent, trace: Trace) -> dict[str, Any]:
    agent_type = AgentType.of(agent)
    if agent_type is None:
        raise ValueError(
            f"hosted execution supports the registered agent types "
            f"({', '.join(member.value for member in AgentType)}); got {type(agent).__name__}"
        )
    parent = parent_trace(cast("str", trace.trace_id))
    row = PlatformRow.of(task)
    submission = {
        "trace_id": str(uuid.UUID(trace.trace_id)),
        "job_id": str(uuid.UUID(trace.job_id)),
        "group_id": trace.group_id,
        "parent_trace_id": str(parent) if parent is not None else None,
        "env": row.env,
        "task": row.id,
        "slug": row.slug,
        "args": row.args,
        "runtime_config": row.runtime_config or None,
        "verifier": row.verifier and row.verifier.model_dump(mode="json", exclude_none=True),
        "agent": {
            "type": agent_type.value,
            "config": {
                **agent.dump(),
                **(task.agent_config or {}),
                "timeout_seconds": task.timeout,
            },
        },
    }
    return {key: value for key, value in submission.items() if value is not None}


async def _final_state(
    platform: PlatformClient, trace_id: uuid.UUID, poll_interval: float
) -> _TraceState:
    task = asyncio.current_task()
    while True:
        # httpx2 can swallow a cancellation that lands mid-request, which
        # would leave a timed-out or cancelled rollout polling forever.
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        state = await platform.aget(f"/trace/{trace_id}", _TraceState)
        if state["status"] in get_args(TraceStatus):
            return state
        await asyncio.sleep(poll_interval)


def _grade(state: _TraceState) -> Grade:
    if (evaluation := state.get("evaluation_result")) is not None:
        return Grade.model_validate(evaluation, by_name=False)
    error = state.get("error") or None
    if (reward := state.get("reward")) is not None:
        return Grade(reward=reward, content=error)
    ungraded = f"the rollout ended as {state['status']} without a grade"
    return Grade(reward=0.0, is_error=True, content=error or ungraded)


async def _cancel(platform: PlatformClient, trace_id: uuid.UUID) -> None:
    try:
        async with asyncio.timeout(_CANCEL_TIMEOUT_SECONDS):
            await platform.apost("/rollouts/cancel", json={"trace_id": str(trace_id)})
    except (HudException, TimeoutError) as exc:
        logger.warning("hosted rollout %s cancel failed: %s", trace_id.hex, exc)
