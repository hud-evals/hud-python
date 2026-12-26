from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import uuid
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Concatenate, Generic, cast

from pydantic import ValidationError
from typing_extensions import TypeVar

from hud.telemetry import flush
from hud.types.task import Task
from hud.utils.modules import load_modules
from hud.utils.validation import validation_problems

from .job import Job, job_enter
from .run import configured, rollout, timed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from hud.types.agent import Agent
    from hud.types.runtime import Provider, RuntimeConfig
    from hud.types.trace import Trace

logger = logging.getLogger("hud.eval.taskset")

TaskT = TypeVar("TaskT", bound=Task, default=Task)
TaskT_co = TypeVar("TaskT_co", bound=Task, covariant=True, default=Task)


def _with_task_paths(task: TaskT, convert: Callable[[Path], Path]) -> TaskT:
    changes: dict[str, RuntimeConfig | Task] = {}
    if task.runtime_config is not None:
        changes["runtime_config"] = task.runtime_config.with_paths(convert)
    if task.verifier is not None:
        changes["verifier"] = _with_task_paths(task.verifier, convert)
    return task.model_copy(update=changes)


class Taskset(Generic[TaskT_co]):
    """A named, ordered collection of tasks, keyed by slug."""

    def __init__(
        self,
        name: str | None = None,
        tasks: Iterable[TaskT_co] = (),
        *,
        taskset_id: str | None = None,
    ) -> None:
        self.name = name or "taskset"
        self.taskset_id = taskset_id
        rows = list(tasks)
        counts = Counter(task.slug for task in rows)
        duplicates = [f"{slug} ({n} rows)" for slug, n in sorted(counts.items()) if n > 1]
        if duplicates:
            raise ValueError(
                f"duplicate task slugs: {'; '.join(duplicates)}. Give each row its own slug="
            )
        self.tasks: dict[str, TaskT_co] = {task.slug: task for task in rows}

    @classmethod
    def from_file(cls, path: str | Path, task_type: type[TaskT] | None = None) -> Taskset[TaskT]:
        """Load rows of ``task_type`` from Python source, a directory, or a JSON or JSONL file."""
        source = Path(path)
        if source.suffix == ".py" or source.is_dir():
            source = source.resolve()
            row_type = cast("type[TaskT]", task_type or Task)
            modules, skipped = load_modules(source)
            found: dict[int, TaskT] = {}
            for module in modules:
                listed = getattr(module, "tasks", None)
                for task in listed if isinstance(listed, Iterable) else ():
                    if not isinstance(task, row_type):
                        raise ValueError(
                            f"{module.__file__}: `tasks` must list {row_type.__name__} rows; it "
                            f"has a {type(task).__name__}"
                        )
                    found[id(task)] = task
            if skipped and not found:
                raise ValueError("; ".join([f"No tasks in {source}", *skipped]))
            if not found:
                logger.warning("%s lists no tasks; a Python file lists them in `tasks`", source)
            return Taskset(source.stem if source.is_file() else source.name, found.values())
        if source.suffix not in (".json", ".jsonl"):
            raise ValueError(f"unsupported taskset source: {source}")
        if task_type is None:
            raise ValueError(
                f"{source}: its rows do not name their class; pass it, such as "
                "Taskset.from_file(path, HudTask)"
            )
        text = source.read_text(encoding="utf-8")
        try:
            if source.suffix == ".jsonl":
                entries = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                data = json.loads(text)
                entries = data if isinstance(data, list) else [data]
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}: {exc}") from exc
        base = source.parent.resolve()
        tasks: list[TaskT] = []
        for number, entry in enumerate(entries, start=1):
            try:
                task = task_type.model_validate(entry)
            except ValidationError as exc:
                raise ValueError(f"{source}: task {number}: {validation_problems(exc)}") from exc
            tasks.append(_with_task_paths(task, lambda path: (base / path).resolve()))
        return Taskset(source.stem, tasks)

    def to_file(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix not in (".json", ".jsonl"):
            raise ValueError(
                f"unsupported taskset export format: {target.suffix}; use .json or .jsonl"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        base = target.parent.resolve()
        data = [
            _with_task_paths(
                task, lambda path: Path(os.path.relpath(path.resolve(), base))
            ).model_dump(mode="json", exclude_none=True)
            for task in self
        ]
        if target.suffix == ".json":
            text = json.dumps(data, indent=2) + "\n"
        else:
            text = "".join(json.dumps(entry) + "\n" for entry in data)
        target.write_text(text, encoding="utf-8")
        return target

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self) -> Iterator[TaskT_co]:
        return iter(self.tasks.values())

    def __getitem__(self, slug: str) -> TaskT_co:
        return self.tasks[slug]

    def items(self) -> Iterator[tuple[str, TaskT_co]]:
        return iter(self.tasks.items())

    def filter(self, slugs: Iterable[str]) -> Taskset[TaskT_co]:
        selected = set(slugs)
        return Taskset(
            self.name,
            (task for slug, task in self.tasks.items() if slug in selected),
            taskset_id=self.taskset_id,
        )

    def exclude(self, slugs: Iterable[str]) -> Taskset[TaskT_co]:
        return self.filter(self.tasks.keys() - set(slugs))

    async def run(
        self,
        agent: Agent,
        *,
        runtime: Provider,
        group: int | None = None,
        max_concurrent: int | None = None,
        job: Job | None = None,
        agent_timeout: float | None = None,
        rollout_timeout: float | None = None,
    ) -> Job:
        shared = isinstance(runtime, contextlib.AbstractAsyncContextManager)
        async with runtime if shared else contextlib.nullcontext():
            job = await run_job(
                self,
                agent,
                start=functools.partial(rollout, runtime=runtime, rollout_timeout=rollout_timeout),
                group=group,
                max_concurrent=max_concurrent,
                job=job,
                agent_timeout=agent_timeout,
                rollout_timeout=rollout_timeout,
            )
        if not await asyncio.to_thread(flush, timeout=120.0):
            logger.warning("telemetry flush did not fully drain within 120s; some spans may lag")
        return job


async def run_job(
    taskset: Taskset[TaskT],
    agent: Agent,
    *,
    start: Callable[Concatenate[TaskT, Agent, ...], Awaitable[Trace]],
    group: int | None = None,
    max_concurrent: int | None = None,
    job: Job | None = None,
    agent_timeout: float | None = None,
    rollout_timeout: float | None = None,
) -> Job:
    """Run each row of ``taskset`` ``group`` times with ``start``, as one job."""
    if max_concurrent is not None and max_concurrent < 1:
        raise ValueError("max_concurrent must be >= 1")
    group = (job.group if job else 1) if group is None else group
    if group < 1:
        raise ValueError("group must be >= 1")
    runs = [configured(agent, timed(task, agent_timeout, rollout_timeout)) for task in taskset]

    if job is None:
        name = runs[0][1].slug if len(runs) == 1 else f"{taskset.name} ({len(runs)} tasks)"
        if group > 1:
            name += f" ({group} times)"
        job = Job(name=name, group=group, taskset_id=taskset.taskset_id)
    job_id = job.id
    await job_enter(job_id, name=job.name, group=job.group, taskset_id=job.taskset_id)
    limit = asyncio.Semaphore(max_concurrent) if max_concurrent else contextlib.nullcontext()

    async def run_one(agent: Agent, task: TaskT, *, group_id: str) -> Trace:
        async with limit:
            return await start(task, agent, job_id=job_id, group_id=group_id)

    logger.info(
        "running %d rollouts (%d tasks x %d group)%s",
        len(runs) * group,
        len(runs),
        group,
        f", max_concurrent={max_concurrent}" if max_concurrent else "",
    )
    group_ids = [uuid.uuid4().hex for _ in runs]
    traces = await asyncio.gather(
        *(
            run_one(*run, group_id=group_id)
            for run, group_id in zip(runs, group_ids, strict=True)
            for _ in range(group)
        )
    )
    job.traces.extend(traces)
    return job
