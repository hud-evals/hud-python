from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any, get_args

from pydantic import BaseModel, Field, JsonValue

from hud.agents import OracleAgent
from hud.cli.platform_row import PlatformRow, stored_config
from hud.types.trace import TraceStatus
from hud.utils.exceptions import HudError, HudRequestError
from hud.utils.platform import Page

if TYPE_CHECKING:
    from collections.abc import Collection

    from hud.environment.task import HudTask
    from hud.eval.taskset import Taskset
    from hud.types.agent import Agent, AgentConfig
    from hud.utils.platform import PlatformClient

logger = logging.getLogger("hud.cli.hosted")


class Submission(BaseModel):
    """One hosted run of a task, as ``/rollouts/submit`` takes it."""

    job_id: uuid.UUID
    trace_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    group_id: str
    env: str
    task: str
    slug: str
    args: dict[str, Any]
    runtime_config: dict[str, Any] | None
    verifier: PlatformRow | None
    agent: dict[str, JsonValue]
    timeout_seconds: float | None = Field(gt=0, allow_inf_nan=False)


class HostedTrace(BaseModel, extra="allow"):
    """The platform's row for one run; ``refused`` when it never took the run."""

    id: uuid.UUID
    task_slug: str | None = None
    status: str
    reward: float | None = None
    error: str | None = None
    grade_error: str | None = None


def submissions(
    job_id: uuid.UUID,
    taskset: Taskset[HudTask],
    kind: type[Agent[Any]],
    config: AgentConfig,
    *,
    group: int,
    agent_timeout: float | None,
) -> list[Submission]:
    """The runs of ``taskset``, ``group`` for each task."""
    runs: list[Submission] = []
    for task in taskset:
        if task.then:
            raise ValueError(f"{task.slug!r} is a run of several tasks, which HUD cannot host yet")
        if kind is OracleAgent and (taskset.taskset_id is None or task.solution is None):
            raise ValueError(
                "a hosted oracle carries out the solutions a platform taskset stores, and it has "
                f"none for task {task.slug!r}: upload the task and its solution with `hud sync "
                "tasks`, or run the oracle on this machine with `python -m hud.run`"
            )
        settings = config
        if task.agent_config is not None:
            try:
                settings = config.with_overrides(task.agent_config)
            except ValueError as exc:
                raise ValueError(f"task {task.slug!r} sets agent_config: {exc}") from exc
        group_id = uuid.uuid4().hex
        runs += [
            Submission(
                job_id=job_id,
                group_id=group_id,
                env=task.env,
                task=task.id,
                slug=task.slug,
                args=task.args,
                runtime_config=stored_config(task.runtime_config) if task.runtime_config else None,
                verifier=PlatformRow.of(task.verifier) if task.verifier else None,
                agent=kind(settings).dump(),
                timeout_seconds=task.timeout or agent_timeout,
            )
            for _ in range(group)
        ]
    return runs


async def run_hosted(
    platform: PlatformClient,
    job_id: uuid.UUID,
    taskset: Taskset[HudTask],
    runs: Collection[Submission],
    *,
    max_concurrent: int,
) -> list[HostedTrace]:
    """Submit ``runs`` of ``taskset`` as one job and wait for them to end."""
    entry = {
        "name": taskset.name,
        "taskset_id": taskset.taskset_id,
        "max_concurrent": max_concurrent,
    }
    await platform.apost(f"/trace/job/{job_id}/enter", json=entry)
    try:
        refused = await _submit(platform, runs)
        ended = await _follow(platform, job_id, {run.trace_id for run in runs} - refused.keys())
    except asyncio.CancelledError:
        try:
            async with asyncio.timeout(5):
                await platform.apost("/rollouts/cancel_job", json={"job_id": str(job_id)})
        except (HudError, TimeoutError) as exc:
            logger.warning("cancelling job %s failed: %s", job_id, exc)
        raise
    return list((refused | ended).values())


async def _submit(
    platform: PlatformClient, runs: Collection[Submission]
) -> dict[uuid.UUID, HostedTrace]:
    limit = asyncio.Semaphore(20)
    refused: dict[uuid.UUID, HostedTrace] = {}

    async def submit(run: Submission) -> None:
        async with limit:
            try:
                await platform.apost(
                    "/rollouts/submit", json=run.model_dump(mode="json", exclude_none=True)
                )
            except HudError as exc:
                refused[run.trace_id] = HostedTrace(
                    id=run.trace_id, task_slug=run.slug, status="refused", error=exc.message
                )

    await asyncio.gather(*map(submit, runs))
    return refused


async def _follow(
    platform: PlatformClient, job_id: uuid.UUID, submitted: Collection[uuid.UUID]
) -> dict[uuid.UUID, HostedTrace]:
    path = f"/jobs/{job_id}/traces"
    while True:
        try:
            listed = await platform.aget_all(path, Page[HostedTrace], limit=1000)
        except HudError as exc:
            if (
                isinstance(exc, HudRequestError)
                and exc.status_code != 429
                and (exc.status_code or 0) < 500
            ):
                raise
            logger.warning("reading job %s failed, trying again: %s", job_id, exc.message)
        else:
            traces = {trace.id: trace for trace in listed}
            ended = all(trace.status in get_args(TraceStatus.__value__) for trace in listed)
            if ended and traces.keys() >= set(submitted):
                return traces
        await asyncio.sleep(5)
