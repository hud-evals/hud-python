from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from hud.utils.arguments import key_values

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from pydantic import JsonValue

    from hud.environment.task import HudTask

    from .job import Job
    from .taskset import Taskset

logger = logging.getLogger("hud.eval.command")

CONFIG_HELP = (
    "A setting of the agent, as key=value (reasoning_effort=high, gateway=true); the value is "
    "read as JSON when it parses (5, true, {...}), else as text"
)


def show_logs(*, verbose: bool) -> None:
    """Write an evaluation's progress to stderr, or everything ``hud`` logs."""
    logging.basicConfig(format="%(message)s")
    if verbose:
        logging.getLogger("hud").setLevel(logging.DEBUG)
    else:
        logging.getLogger("hud.eval").setLevel(logging.INFO)


def agent_settings(pairs: Iterable[str], *, model: str | None) -> dict[str, JsonValue]:
    """``--model`` and the ``--config`` values, each read as JSON when it parses, else as text."""
    settings: dict[str, JsonValue] = {"model": model} if model else {}
    for key, text in key_values(pairs, option="--config"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        if settings.setdefault(key, value) != value:
            raise ValueError(f"{key} is given two different values")
    return settings


def split_ids(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def select_rows(
    taskset: Taskset[HudTask], task_ids: Collection[str], *, every: bool
) -> Taskset[HudTask]:
    """The rows ``task_ids`` names by slug, id or index, else the first, or ``every`` one."""
    if not taskset:
        raise ValueError(f"No tasks in {taskset.name}")
    if task_ids:
        names = {row.slug: {row.slug, row.id, str(index)} for index, row in enumerate(taskset)}
        if unmatched := set(task_ids).difference(*names.values()):
            raise ValueError(f"No tasks matching: {', '.join(sorted(unmatched))}")
        return taskset.filter(slug for slug, own in names.items() if not own.isdisjoint(task_ids))
    if every or len(taskset) == 1:
        return taskset
    logger.warning(
        "Running only the first of %d tasks. Add --all or --task-ids to run others.", len(taskset)
    )
    return taskset.filter([next(iter(taskset)).slug])


def result(
    job: Job, rows: Taskset[HudTask], *, source: str, seconds: float
) -> dict[str, JsonValue]:
    """The finished ``job`` as ``--json`` writes it."""
    traces = job.results
    errors = len(job.errors)
    return {
        "job_id": job.id,
        "source": source,
        "run_count": len(job.traces),
        "mean_reward": job.reward if errors < len(job.traces) else None,
        "error_count": errors,
        "elapsed_seconds": seconds,
        "runs": [
            {
                "task_id": row.id,
                "slug": row.slug,
                "reward": trace.reward,
                "is_error": trace.grade is None,
                "trace_error": trace.error if trace.is_error else None,
                "trace_id": trace.trace_id,
            }
            for row in rows
            for trace in traces[row.slug]
        ],
    }


def summary(job: Job, *, seconds: float) -> str:
    """A line for each run of ``job``, then its mean reward."""
    lines: list[str] = []
    for trace in job.traces:
        score = "error" if trace.reward is None else f"{trace.reward:.3f}"
        cause = trace.error if trace.is_error else None
        lines.append("  ".join(filter(None, (score, trace.slug, trace.trace_id, cause))))
    runs, errors = len(job.traces), len(job.errors)
    mean = f"{job.reward:.3f}" if errors < runs else "none graded"
    lines.append(f"mean reward {mean}, {runs} run(s), {errors} error(s), {seconds:.1f}s")
    return "\n".join(lines)
