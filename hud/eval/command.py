from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, JsonValue

from hud.agents import resolve_agent
from hud.utils.arguments import key_values
from hud.utils.process import run_until_terminated

from .run import configured, timed

if TYPE_CHECKING:
    from collections.abc import Collection, Coroutine, Iterable

    from hud.environment.task import HudTask
    from hud.types.agent import Agent

    from .job import Job
    from .taskset import Taskset

logger = logging.getLogger("hud.eval.command")


def show_logs(*, verbose: bool) -> None:
    """Write an evaluation's progress to stderr, or everything ``hud`` logs."""
    logging.basicConfig(format="%(message)s")
    if verbose:
        logging.getLogger("hud").setLevel(logging.DEBUG)
    else:
        logging.getLogger("hud.eval").setLevel(logging.INFO)


def load_agent(name: str, config: Iterable[str], *, model: str | None, gateway: bool) -> Agent:
    """The agent ``name`` stands for, a model name included, with the settings it is given."""
    kind, named = resolve_agent(name)
    given: list[tuple[str, JsonValue]] = [("model", value) for value in (named, model) if value]
    if gateway:
        given.append(("gateway", True))
    for key, text in key_values(config, option="--config"):
        try:
            given.append((key, json.loads(text)))
        except json.JSONDecodeError:
            given.append((key, text))
    settings: dict[str, JsonValue] = {}
    for key, value in given:
        if key in settings:
            raise ValueError(
                f"{key} is set more than once; --model, --gateway and a model name in place of "
                "the agent each set one, as --config does"
            )
        settings[key] = value
    agent = kind.cls
    return agent(agent.config_cls.model_validate(settings))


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


def check_run(agent: Agent, rows: Iterable[HudTask], agent_timeout: float | None) -> None:
    """Refuse what ``Taskset.run`` would refuse of ``agent`` on ``rows``."""
    for row in rows:
        configured(agent, timed(row, agent_timeout, None))


class RunReport(BaseModel):
    """One run of a finished evaluation; its reward is null when it was not graded."""

    task_id: str
    slug: str
    reward: float | None
    is_error: bool
    trace_error: str | None
    trace_id: str | None


class Report(BaseModel):
    """What an evaluation prints; its mean is null when no run was graded."""

    job_id: str
    source: str
    run_count: int
    mean_reward: float | None
    error_count: int
    elapsed_seconds: float
    runs: list[RunReport]

    def __str__(self) -> str:
        lines = [
            "  ".join(
                filter(None, (_score(run.reward, "error"), run.slug, run.trace_id, run.trace_error))
            )
            for run in self.runs
        ]
        mean = _score(self.mean_reward, "none graded")
        lines.append(
            f"mean reward {mean}, {self.run_count} run(s), {self.error_count} error(s), "
            f"{self.elapsed_seconds:.1f}s"
        )
        return "\n".join(lines)


def _score(reward: float | None, missing: str) -> str:
    return missing if reward is None else f"{reward:.3f}"


def run_and_report(
    evaluation: Coroutine[Any, Any, Job], rows: Taskset[HudTask], *, source: str
) -> Report:
    """Run ``evaluation`` of ``rows`` to its end and report on it."""
    started = time.monotonic()
    job = run_until_terminated(evaluation)
    traces = job.results
    errors = len(job.errors)
    return Report(
        job_id=job.id,
        source=source,
        run_count=len(job.traces),
        mean_reward=job.reward if errors < len(job.traces) else None,
        error_count=errors,
        elapsed_seconds=time.monotonic() - started,
        runs=[
            RunReport(
                task_id=row.id,
                slug=row.slug,
                reward=trace.reward,
                is_error=trace.grade is None,
                trace_error=trace.error if trace.is_error else None,
                trace_id=trace.trace_id,
            )
            for row in rows
            for trace in traces[row.slug]
        ],
    )
