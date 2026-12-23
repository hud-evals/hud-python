from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any, NotRequired, cast

from pydantic import AliasChoices, BaseModel, Field, JsonValue
from typing_extensions import TypedDict

from hud.agents import AgentType
from hud.environment.task import HudTask
from hud.telemetry.context import parent_trace
from hud.types.runtime import RuntimeConfig
from hud.types.solution import Solution
from hud.types.trace import Grade, Step, Trace
from hud.utils.exceptions import HudException
from hud.utils.platform import PlatformClient

from .run import validate_rollout_timeouts

if TYPE_CHECKING:
    from hud.agents.base import Agent
    from hud.runtime.hosted import HostedRuntime
    from hud.types.trace import TraceStatus

logger = logging.getLogger("hud.eval")

_TERMINAL_TRACE_STATUSES = frozenset({"completed", "error", "cancelled", "timeout"})
_CANCEL_TIMEOUT_SECONDS = 5.0


class PlatformRow(BaseModel):
    """A HUD row as the platform's task fields carry it, with ``metadata`` as ``columns``."""

    env: str
    id: str = Field(validation_alias=AliasChoices("id", "scenario"))
    slug: str = Field(validation_alias=AliasChoices("slug", "name"))
    args: dict[str, Any] = {}
    agent_config: dict[str, Any] | None = None
    columns: dict[str, JsonValue] | None = None
    runtime_config: dict[str, Any] | None = None
    validation: list[dict[str, JsonValue]] | None = None
    verifier: PlatformRow | None = None

    @classmethod
    def of(cls, task: HudTask) -> PlatformRow:
        """``task`` in the platform's fields; its solution is its one ``validation`` entry."""
        return cls(
            env=task.env,
            id=task.id,
            slug=task.slug,
            args=task.args,
            agent_config=task.agent_config,
            columns=task.metadata or None,
            runtime_config=None
            if task.runtime_config is None
            else task.runtime_config.model_dump(mode="json", exclude_unset=True),
            validation=None if task.solution is None else [task.solution.model_dump(mode="json")],
            verifier=None if task.verifier is None else cls.of(task.verifier),
        )

    def task(self) -> HudTask:
        """The row as a ``HudTask``; ``validation`` entries other than the solution are dropped."""
        validation = self.validation or []
        solutions = [entry for entry in validation if entry.get("kind") == "solution"]
        if dropped := len(validation) - len(solutions):
            logger.warning(
                "task %r: dropped %d validation entries that are not a solution", self.slug, dropped
            )
        if len(solutions) > 1:
            raise ValueError(
                f"task {self.slug!r} has {len(solutions)} solution rows; a task has one"
            )
        return HudTask(
            env=self.env,
            id=self.id,
            slug=self.slug,
            args=self.args,
            agent_config=self.agent_config,
            metadata=self.columns or {},
            runtime_config=None
            if self.runtime_config is None
            else RuntimeConfig.model_validate(self.runtime_config),
            solution=Solution.model_validate(solutions[0]) if solutions else None,
            verifier=None if self.verifier is None else self.verifier.task(),
        )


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
    trace_id: str | None = None,
    rollout_timeout: float | None = None,
) -> Trace:
    trace_id = trace_id or uuid.uuid4().hex
    parent = parent_trace(trace_id)
    parent_trace_id = str(parent) if parent is not None else None
    validate_rollout_timeouts(task, agent, rollout_timeout)
    try:
        if rollout_timeout is None:
            state = await _submit_and_await(
                task,
                agent,
                job_id=job_id,
                group_id=group_id,
                trace_id=trace_id,
                parent_trace_id=parent_trace_id,
                poll_interval=runtime.poll_interval,
            )
        else:
            async with asyncio.timeout(rollout_timeout):
                state = await _submit_and_await(
                    task,
                    agent,
                    job_id=job_id,
                    group_id=group_id,
                    trace_id=trace_id,
                    parent_trace_id=parent_trace_id,
                    poll_interval=runtime.poll_interval,
                )
        trace = _fold(state, trace_id)
    except asyncio.CancelledError:
        await _cancel(trace_id)
        raise
    except TimeoutError:
        assert rollout_timeout is not None
        await _cancel(trace_id)
        detail = f"hosted rollout {trace_id} did not finish within {rollout_timeout:g}s"
        logger.warning(detail)
        trace = Trace.failed(detail)
        trace.status = "timeout"
    except (HudException, ValueError) as exc:
        logger.warning("hosted rollout failed: %s", exc)
        trace = Trace.failed(str(exc))
    trace.trace_id = trace_id
    trace.job_id = job_id
    trace.group_id = group_id
    trace.slug = task.slug
    return trace


async def _submit_and_await(
    task: HudTask,
    agent: Agent,
    *,
    job_id: str,
    group_id: str | None,
    trace_id: str,
    parent_trace_id: str | None,
    poll_interval: float,
) -> _TraceState:
    agent_type = AgentType.of(agent)
    if agent_type is None:
        raise ValueError(
            f"hosted execution supports the registered agent types "
            f"({', '.join(member.value for member in AgentType)}); got {type(agent).__name__}"
        )
    spec = {"type": agent_type.value, "config": {**agent.dump(), **(task.agent_config or {})}}
    platform = PlatformClient.from_settings()
    payload: dict[str, Any] = {
        "trace_id": str(uuid.UUID(trace_id)),
        "job_id": str(uuid.UUID(job_id)),
        "env": task.env,
        "task": task.id,
        "slug": task.slug,
        "args": task.args,
        "agent": spec,
    }
    if group_id is not None:
        payload["group_id"] = group_id
    if parent_trace_id is not None:
        payload["parent_trace_id"] = parent_trace_id
    if task.runtime_config is not None:
        runtime_config = task.runtime_config.model_dump(mode="json", exclude_unset=True)
        if runtime_config:
            payload["runtime_config"] = runtime_config
    if task.verifier is not None:
        payload["verifier"] = PlatformRow.of(task.verifier).model_dump(
            mode="json", exclude_none=True
        )
    await platform.apost("/rollouts/submit", json=payload)
    return await _await_terminal(platform, payload["trace_id"], poll_interval)


def _fold(state: _TraceState, trace_id: str) -> Trace:
    trace = Trace()
    # The poll loop only returns terminal states.
    trace.status = cast("TraceStatus", state["status"])
    error = state.get("error")
    if error:
        trace.record(Step(source="system", error=error))
    reward = state.get("reward")
    grade_error = error or None
    if reward is None and grade_error is None:
        grade_error = {
            "cancelled": "rollout was cancelled before grading",
            "error": "rollout failed before grading",
            "timeout": "rollout timed out before grading",
        }.get(trace.status, "rollout finished without a grade")
    evaluation_result = state.get("evaluation_result")
    trace.grade = (
        Grade.model_validate(evaluation_result, by_name=False)
        if evaluation_result is not None
        else Grade(
            reward=reward if reward is not None else 0.0,
            is_error=reward is None,
            content=grade_error,
        )
    )
    trace.runtime = f"hud://trace/{trace_id}"
    return trace


async def _await_terminal(
    platform: PlatformClient, trace_id: str, poll_interval: float
) -> _TraceState:
    task = asyncio.current_task()
    while True:
        # httpx2 can swallow a cancellation that lands mid-request, which
        # would leave a timed-out or cancelled rollout polling forever.
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        state = await platform.aget(f"/trace/{trace_id}", _TraceState)
        if state["status"] in _TERMINAL_TRACE_STATUSES:
            return state
        await asyncio.sleep(poll_interval)


async def _cancel(trace_id: str) -> None:
    try:
        async with asyncio.timeout(_CANCEL_TIMEOUT_SECONDS):
            await PlatformClient.from_settings().apost(
                "/rollouts/cancel", json={"trace_id": str(uuid.UUID(trace_id))}
            )
    except (HudException, TimeoutError) as exc:
        logger.warning("hosted rollout %s cancel failed: %s", trace_id, exc)
