from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic import JsonValue

    from hud.eval.taskset import Taskset
    from hud.types.task import Task

logger = logging.getLogger("hud.command")


def key_values(pairs: Iterable[str], *, label: str) -> list[tuple[str, str]]:
    """``KEY=VALUE`` arguments as pairs."""
    values: list[tuple[str, str]] = []
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"{label} expects KEY=VALUE, got {pair!r}")
        values.append((key.strip(), value.strip()))
    return values


def read_settings(pairs: Iterable[str], model: str | None) -> dict[str, JsonValue]:
    """An agent's ``model`` and its ``KEY=VALUE`` settings, where a value may be JSON."""
    settings: dict[str, JsonValue] = {} if model is None else {"model": model}
    for key, text in key_values(pairs, label="--config"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        if settings.setdefault(key, value) != value:
            raise ValueError(f"the agent setting {key} is given two different values")
    return settings


def select_tasks[TaskT: Task](
    taskset: Taskset[TaskT], task_ids: str | None, *, all: bool
) -> Taskset[TaskT]:
    """The tasks in ``task_ids``, by slug or index; else ``all``, or the first."""
    if not taskset:
        raise ValueError(f"taskset {taskset.name!r} has no tasks")
    slugs = list(taskset.tasks)
    if task_ids:
        named = {str(index): slug for index, slug in enumerate(slugs)} | {s: s for s in slugs}
        wanted = [task_id.strip() for task_id in task_ids.split(",")]
        if unknown := [task_id for task_id in wanted if task_id not in named]:
            raise ValueError(f"taskset {taskset.name!r} has no task {', '.join(unknown)}")
        return taskset.filter(named[task_id] for task_id in wanted)
    if all or len(slugs) == 1:
        return taskset
    logger.warning("Running the first of %d tasks; --all runs them all", len(slugs))
    return taskset.filter(slugs[:1])
