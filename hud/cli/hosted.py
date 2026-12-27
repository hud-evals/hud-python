from __future__ import annotations

import asyncio
import logging
import math
import uuid
from typing import TYPE_CHECKING, Any, get_args

from pydantic import BaseModel, Field, JsonValue

from hud.agents import OracleAgent
from hud.cli.platform_row import PlatformRow
from hud.eval.command import RunReport
from hud.types.trace import TraceStatus
from hud.utils.exceptions import HudError, HudRequestError
from hud.utils.platform import Page

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from hud.environment.task import HudTask
    from hud.eval.taskset import Taskset
    from hud.types.agent import Agent
    from hud.utils.platform import PlatformClient

logger = logging.getLogger("hud.cli.hosted")

_POLL_INTERVAL_SECONDS = 5.0
_CANCEL_TIMEOUT_SECONDS = 5.0
_REQUESTS_AT_ONCE = 20
_PAGE_SIZE = 1000


class Submission(BaseModel):
    """One run of a task, as the platform's submit route takes it."""

    trace_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    group_id: str
    env: str
    task: str
    slug: str
    args: dict[str, Any]
    runtime_config: dict[str, Any] | None
    verifier: PlatformRow | None
    agent: dict[str, JsonValue]
    timeout_seconds: float | None


class _HostedTrace(BaseModel):
    id: uuid.UUID
    status: str
    reward: float | None = None
    error: str | None = None
    grade_error: str | None = None


def submissions(
    taskset: Taskset[HudTask], agent: Agent, *, group: int, agent_timeout: float | None
) -> list[Submission]:
    """Every run of ``taskset``, refusing a task that ``agent`` cannot run."""
    if agent_timeout is not None and not 0 < agent_timeout < math.inf:
        raise ValueError(f"the agent timeout must be a number above 0, got {agent_timeout:g}")
    oracle = isinstance(agent, OracleAgent)
    if oracle and taskset.taskset_id is None:
        raise ValueError(
            "a hosted oracle carries out the solutions a platform taskset stores: upload these "
            "tasks with `hud sync tasks` and run that taskset, or run the oracle on this machine "
            "with `python -m hud.eval`"
        )
    runs: list[Submission] = []
    for task in taskset:
        if oracle and task.solution is None:
            raise ValueError(f"the oracle carries out a task's solution; {task.slug!r} has none")
        row = PlatformRow.of(task.model_copy(update={"solution": None}))
        config = agent.config
        if task.agent_config is not None:
            try:
                config = config.with_overrides(task.agent_config)
            except ValueError as exc:
                raise ValueError(f"task {task.slug!r} sets agent_config: {exc}") from exc
        group_id = uuid.uuid4().hex
        runs += [
            Submission(
                group_id=group_id,
                env=row.env,
                task=row.id,
                slug=row.slug,
                args=row.args,
                runtime_config=row.runtime_config,
                verifier=row.verifier,
                agent=type(agent)(config).dump(),
                timeout_seconds=agent_timeout if task.timeout is None else task.timeout,
            )
            for _ in range(group)
        ]
    return runs


async def run_hosted(
    platform: PlatformClient,
    runs: Collection[Submission],
    *,
    job_id: uuid.UUID,
    name: str,
    taskset_id: str | None,
    max_concurrent: int,
) -> list[RunReport]:
    """Submit ``runs`` as one job, follow it until every run has ended, and report each."""
    job = {"name": name, "taskset_id": taskset_id, "max_concurrent": max_concurrent}
    await platform.apost(f"/trace/job/{job_id}/enter", json=job)
    try:
        refusals = await _submit(platform, job_id, runs)
        traces = await _follow(platform, job_id, runs, refusals)
    except asyncio.CancelledError:
        await _cancel(platform, job_id)
        raise
    return [_report(run, traces.get(run.trace_id), refusals.get(run.trace_id)) for run in runs]


async def _submit(
    platform: PlatformClient, job_id: uuid.UUID, runs: Collection[Submission]
) -> dict[uuid.UUID, str]:
    limit = asyncio.Semaphore(_REQUESTS_AT_ONCE)

    async def submit(run: Submission) -> str | None:
        body = {"job_id": str(job_id), **run.model_dump(mode="json", exclude_none=True)}
        async with limit:
            try:
                await platform.apost("/rollouts/submit", json=body)
            except HudError as exc:
                return exc.message
        return None

    refusals = await asyncio.gather(*map(submit, runs))
    return {
        run.trace_id: refusal
        for run, refusal in zip(runs, refusals, strict=True)
        if refusal is not None
    }


async def _follow(
    platform: PlatformClient,
    job_id: uuid.UUID,
    runs: Collection[Submission],
    refusals: Mapping[uuid.UUID, str],
) -> dict[uuid.UUID, _HostedTrace]:
    while True:
        try:
            traces = await _traces(platform, job_id)
        except HudError as exc:
            if (
                isinstance(exc, HudRequestError)
                and exc.status_code != 429
                and (exc.status_code or 0) < 500
            ):
                raise
            logger.warning("reading job %s failed, trying again: %s", job_id, exc.message)
        else:
            unlisted = {run.trace_id for run in runs} - traces.keys()
            if unlisted <= refusals.keys() and all(
                trace.status in get_args(TraceStatus.__value__) for trace in traces.values()
            ):
                return traces
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)


async def _traces(platform: PlatformClient, job_id: uuid.UUID) -> dict[uuid.UUID, _HostedTrace]:
    traces: dict[uuid.UUID, _HostedTrace] = {}
    offset = 0
    while True:
        page = await platform.aget(
            f"/jobs/{job_id}/traces",
            Page[_HostedTrace],
            params={"limit": _PAGE_SIZE, "offset": offset},
        )
        traces |= {trace.id: trace for trace in page.items}
        offset += _PAGE_SIZE
        if offset >= page.total:
            return traces


def _report(run: Submission, trace: _HostedTrace | None, refusal: str | None) -> RunReport:
    if trace is None:
        reward, error = None, refusal
    elif trace.grade_error is not None:
        reward, error = None, trace.error or trace.grade_error
    else:
        reward, error = trace.reward, trace.error
    return RunReport(
        task_id=run.task,
        slug=run.slug,
        trace_id=run.trace_id.hex,
        reward=reward,
        trace_error=error,
    )


async def _cancel(platform: PlatformClient, job_id: uuid.UUID) -> None:
    try:
        async with asyncio.timeout(_CANCEL_TIMEOUT_SECONDS):
            await platform.apost("/rollouts/cancel_job", json={"job_id": str(job_id)})
    except (HudError, TimeoutError) as exc:
        logger.warning("cancelling job %s failed: %s", job_id, exc)
