from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from hud.telemetry import is_reporting
from hud.telemetry.context import parent_trace, set_trace_context
from hud.telemetry.exporter import export
from hud.telemetry.span import TRACE_ROOT_SCHEMA
from hud.types.grade import Grade
from hud.types.trace import Observation
from hud.utils.exceptions import HudException
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from pydantic import AwareDatetime, JsonValue

    from hud.types.trace import Trace

logger = logging.getLogger("hud.eval.job")


@dataclass(slots=True, kw_only=True)
class Job:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str
    traces: list[Trace] = field(default_factory=list)
    group: int = 1
    taskset_id: str | None = None

    @property
    def reward(self) -> float:
        """Mean reward over traces whose grade is not an error."""
        graded = [trace.reward for trace in self.traces if not trace.grade.is_error]
        if not graded:
            raise ValueError(
                f"job {self.name!r} has no graded trace ({len(self.errors)} of "
                f"{len(self.traces)} have an error grade); check `job.errors` first"
            )
        return sum(graded) / len(graded)

    @property
    def errors(self) -> list[Trace]:
        return [trace for trace in self.traces if trace.grade.is_error]

    @property
    def results(self) -> dict[str, list[Trace]]:
        """Traces keyed by task slug."""
        out: dict[str, list[Trace]] = {}
        for trace in self.traces:
            out.setdefault(trace.slug or "", []).append(trace)
        return out


async def job_enter(job_id: str, *, name: str, group: int, taskset_id: str | None = None) -> None:
    if not is_reporting():
        return
    await _report(
        f"/trace/job/{job_id}/enter",
        {"name": name, "group": group, "taskset_id": taskset_id},
    )
    logger.info("job: %s/jobs/%s", PlatformClient.from_settings().web_url, uuid.UUID(job_id))


@contextlib.asynccontextmanager
async def reporting(trace: Trace, *, model: str | None) -> AsyncGenerator[None]:
    """Run ``trace`` in its own trace context, reporting its start and its end to the platform."""
    assert trace.trace_id is not None
    parent = parent_trace(trace.trace_id)
    parent_trace_id = parent.hex if parent is not None else None
    identity: dict[str, JsonValue] = {
        "job_id": trace.job_id,
        "group_id": trace.group_id,
        "task_slug": trace.slug,
        "model": model,
        "parent_trace_id": parent_trace_id,
    }
    started_at = datetime.now(UTC)
    with set_trace_context(trace.trace_id, parent_trace_id=parent_trace_id):
        if is_reporting():
            await _report(f"/trace/{trace.trace_id}/enter", identity)
        try:
            yield
        except asyncio.CancelledError:
            # The platform still closes the trace; a hung report must not hold the cancel.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(_report_end(trace, identity, started_at), timeout=5.0)
            raise
        await _report_end(trace, identity, started_at)


async def _report_end(
    trace: Trace, identity: dict[str, JsonValue], started_at: AwareDatetime
) -> None:
    assert trace.trace_id is not None
    error = trace.error if trace.is_error else None
    outcome: dict[str, JsonValue] = {
        "status": trace.status or "completed",
        "reward": trace.reward,
        "error": error,
        "evaluation_result": (
            None if trace.grade == Grade.ungraded() else trace.grade.to_summary()
        ),
        "metadata": trace.extra or None,
    }
    root = Observation(
        name="trace",
        schema=TRACE_ROOT_SCHEMA,
        payload={**identity, **outcome},
        started_at=started_at,
        error=error,
    )
    export(trace.trace_id, root)
    if is_reporting():
        await _report(f"/trace/{trace.trace_id}/exit", outcome)


async def _report(path: str, payload: dict[str, Any]) -> None:
    body = {k: v for k, v in payload.items() if v is not None}
    for attempt in (1, 2):
        try:
            await PlatformClient.from_settings().apost(path, json=body)
            return
        except HudException as exc:
            if attempt == 2:
                logger.warning("platform report %s failed: %s", path, exc)
            else:
                await asyncio.sleep(0.5)
