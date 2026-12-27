from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, computed_field

from hud.utils.arguments import key_values

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from pydantic import JsonValue

    from hud.environment.task import HudTask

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


class RunReport(BaseModel):
    """How one run ended, as ``--json`` writes it."""

    task_id: str
    slug: str
    trace_id: str | None
    reward: float | None
    trace_error: str | None

    @computed_field
    @property
    def is_error(self) -> bool:
        return self.reward is None


class JobReport(BaseModel):
    """How a job ended: ``--json`` writes its fields, and its text is a line for each run."""

    job_id: str
    source: str
    elapsed_seconds: float
    runs: list[RunReport]

    @computed_field
    @property
    def run_count(self) -> int:
        return len(self.runs)

    @computed_field
    @property
    def error_count(self) -> int:
        return sum(run.is_error for run in self.runs)

    @computed_field
    @property
    def mean_reward(self) -> float | None:
        rewards = [run.reward for run in self.runs if run.reward is not None]
        return sum(rewards) / len(rewards) if rewards else None

    def __str__(self) -> str:
        lines: list[str] = []
        for run in self.runs:
            score = "error" if run.reward is None else f"{run.reward:.3f}"
            lines.append("  ".join(filter(None, (score, run.slug, run.trace_id, run.trace_error))))
        mean = "none graded" if self.mean_reward is None else f"{self.mean_reward:.3f}"
        lines.append(
            f"mean reward {mean}, {self.run_count} run(s), {self.error_count} error(s), "
            f"{self.elapsed_seconds:.1f}s"
        )
        return "\n".join(lines)
