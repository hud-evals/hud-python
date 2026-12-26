from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import uuid
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Generic, overload

from pydantic import ValidationError
from typing_extensions import TypeVar

from hud.environment.task import HudTask
from hud.runtimes.hosted import HostedRuntime
from hud.telemetry import flush
from hud.types.task import Task
from hud.utils.modules import iter_modules
from hud.utils.validation import validation_problems

from .hosted import hosted_rollout
from .job import Job, job_enter
from .run import configured, rollout, timed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    from hud.types.agent import Agent
    from hud.types.runtime import Provider, RuntimeConfig
    from hud.types.trace import Trace

logger = logging.getLogger("hud.eval.taskset")

TaskT_co = TypeVar("TaskT_co", bound=Task, covariant=True, default=Task)


def _with_task_paths[TaskT: Task](task: TaskT, convert: Callable[[Path], Path]) -> TaskT:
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
                f"taskset {self.name!r} has duplicate task slugs: {'; '.join(duplicates)}. "
                "Give each row its own slug="
            )
        self.tasks: dict[str, TaskT_co] = {task.slug: task for task in rows}

    @overload
    @classmethod
    def from_file(cls, path: str | Path) -> Taskset: ...

    @overload
    @classmethod
    def from_file[TaskT: Task](cls, path: str | Path, task_type: type[TaskT]) -> Taskset[TaskT]: ...

    @classmethod
    def from_file(cls, path: str | Path, task_type: type[Task] = Task) -> Taskset:
        """The rows of a JSON or JSONL file, or the ``tasks`` of a Python file or a directory's."""
        source = Path(path)
        if source.suffix == ".py" or source.is_dir():
            source = source.resolve()
            found: dict[int, Task] = {}
            for module in iter_modules(source):
                tasks = getattr(module, "tasks", None)
                if tasks is None or isinstance(tasks, ModuleType):
                    continue
                if not isinstance(tasks, Taskset | list):
                    raise ValueError(
                        f"{module.__file__}: `tasks` is not a list of tasks or a Taskset"
                    )
                for task in tasks:
                    if not isinstance(task, task_type):
                        raise ValueError(
                            f"{module.__file__}: `tasks` must list {task_type.__name__} rows; it "
                            f"has a {type(task).__name__}"
                        )
                    found[id(task)] = task
                if isinstance(tasks, Taskset) and source.is_file():
                    return tasks
            if not found:
                raise ValueError(
                    f"{source}: no tasks; list them in a variable `tasks`, a list or a Taskset"
                )
            return Taskset(source.stem if source.is_file() else source.name, found.values())
        if source.suffix not in (".json", ".jsonl"):
            raise ValueError(f"unsupported taskset source: {source}")
        if task_type is Task:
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
        rows: list[Task] = []
        for number, entry in enumerate(entries, start=1):
            try:
                task = task_type.model_validate(entry)
            except ValidationError as exc:
                raise ValueError(f"{source}: task {number}: {validation_problems(exc)}") from exc
            rows.append(_with_task_paths(task, lambda path: (base / path).resolve()))
        return Taskset(source.stem, rows)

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
        runtime: Provider | HostedRuntime,
        group: int | None = None,
        max_concurrent: int | None = None,
        job: Job | None = None,
        agent_timeout: float | None = None,
        rollout_timeout: float | None = None,
    ) -> Job:
        if max_concurrent is not None and max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        group = (job.group if job else 1) if group is None else group
        if group < 1:
            raise ValueError("group must be >= 1")

        rows = Taskset(self.name, [timed(task, agent_timeout, rollout_timeout) for task in self])
        for row in rows:
            configured(agent, row)
        if isinstance(runtime, HostedRuntime):
            starts = [
                functools.partial(hosted_rollout, runtime, row, agent) for row in hud_rows(rows)
            ]
        else:
            starts = [functools.partial(rollout, row, agent, runtime=runtime) for row in rows]

        if job is None:
            name = next(iter(self.tasks)) if len(self) == 1 else f"{self.name} ({len(self)} tasks)"
            if group > 1:
                name += f" ({group} times)"
            job = Job(name=name, group=group, taskset_id=self.taskset_id)
        job_id = job.id
        await job_enter(job_id, name=job.name, group=job.group, taskset_id=job.taskset_id)
        limit = asyncio.Semaphore(max_concurrent) if max_concurrent else contextlib.nullcontext()

        async def run_one(start: Callable[..., Awaitable[Trace]], group_id: str) -> Trace:
            async with limit:
                return await start(
                    job_id=job_id, group_id=group_id, rollout_timeout=rollout_timeout
                )

        logger.info(
            "running %d rollouts (%d tasks x %d group)%s",
            len(self) * group,
            len(self),
            group,
            f", max_concurrent={max_concurrent}" if max_concurrent else "",
        )
        group_ids = [uuid.uuid4().hex for _ in starts]
        shared = isinstance(runtime, contextlib.AbstractAsyncContextManager)
        async with runtime if shared else contextlib.nullcontext():
            traces = await asyncio.gather(
                *(
                    run_one(start, group_id)
                    for start, group_id in zip(starts, group_ids, strict=True)
                    for _ in range(group)
                )
            )
        job.traces.extend(traces)
        if not await asyncio.to_thread(flush, timeout=120.0):
            logger.warning("telemetry flush did not fully drain within 120s; some spans may lag")
        return job


def hud_rows(taskset: Taskset) -> list[HudTask]:
    """The taskset's rows, all of them HUD environment rows, which the platform takes."""
    rows = [task for task in taskset if isinstance(task, HudTask)]
    if len(rows) < len(taskset):
        other = next(task for task in taskset if not isinstance(task, HudTask))
        raise ValueError(
            f"task {other.slug!r} is a {type(other).__name__}, not a HUD environment row; the "
            "CLI and the platform take HUD rows, so run it from Python with hud.rollout or "
            "Taskset.run on another runtime"
        )
    return rows
