from __future__ import annotations

import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from hud.agents import AgentType, resolve_agent
from hud.utils.arguments import key_values
from hud.utils.gateway import resolve_gateway_model

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from pydantic import JsonValue

    from hud.environment.task import HudTask

    from .job import Job
    from .taskset import Taskset

logger = logging.getLogger("hud.eval.command")


class ResolvedAgent(NamedTuple):
    type: AgentType
    config: dict[str, Any]


def read_agent(name: str, settings: Iterable[str], *, model: str | None) -> ResolvedAgent:
    """The agent ``name`` stands for, configured by its ``--config`` pairs and ``--model``."""
    agent_type, model_name = resolve_agent(name)
    given: list[tuple[str, Any]] = []
    for key, text in key_values(settings, option="--config"):
        section, _, setting = key.partition(".")
        if setting and section in {*AgentType}:
            if section != agent_type:
                continue
            key = setting
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        given.append((key, value))
    if model:
        given.append(("model", model))
    config: dict[str, Any] = {"model": model_name} if model_name else {}
    for key, value in given:
        if model_name and key == "model":
            with contextlib.suppress(ValueError):
                value = resolve_gateway_model(str(value)).model_name
        if config.setdefault(key, value) != value:
            raise ValueError(f"{key} is given two values: {config[key]!r} and {value!r}")
    return ResolvedAgent(agent_type, config)


def select_tasks(
    taskset: Taskset[HudTask], task_ids: Collection[str], *, every: bool
) -> Taskset[HudTask]:
    """The rows ``task_ids`` names by slug, id or index, else the first, or ``every`` one."""
    rows = list(taskset)
    if not rows:
        raise ValueError(f"No tasks in {taskset.name}")
    if task_ids:
        names = [{row.slug, row.id, str(index)} for index, row in enumerate(rows)]
        if unmatched := set(task_ids).difference(*names):
            raise ValueError(f"No tasks matching: {', '.join(sorted(unmatched))}")
        rows = [row for row, own in zip(rows, names, strict=True) if not own.isdisjoint(task_ids)]
    elif not every and len(rows) > 1:
        logger.warning(
            "Running only the first of %d tasks. Add --all to run every one, or --task-ids to "
            "pick some.",
            len(rows),
        )
        rows = rows[:1]
    return taskset.filter(row.slug for row in rows)


def report(
    job: Job, taskset: Taskset[HudTask], *, source: str, elapsed: float
) -> dict[str, JsonValue]:
    """The JSON document of a finished evaluation; its mean is null when no run was graded."""
    task_ids = {row.slug: row.id for row in taskset}
    return {
        "job_id": job.id,
        "source": source,
        "run_count": len(job.traces),
        "mean_reward": job.reward if len(job.errors) < len(job.traces) else None,
        "error_count": len(job.errors),
        "elapsed_seconds": elapsed,
        "runs": [
            {
                "task_id": task_ids[cast("str", trace.slug)],
                "slug": trace.slug,
                "reward": trace.reward,
                "is_error": trace.grade is None,
                "trace_error": trace.error if trace.is_error else None,
                "trace_id": trace.trace_id,
            }
            for trace in job.traces
        ],
    }
