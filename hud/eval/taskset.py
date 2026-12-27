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
from typing import TYPE_CHECKING

from pydantic import ValidationError

from hud.environment.task import HudTask
from hud.runtimes.compose import with_paths
from hud.runtimes.hosted import HostedRuntime
from hud.telemetry import flush
from hud.types.task import Task
from hud.utils.exceptions import HudRequestError
from hud.utils.modules import iter_modules
from hud.utils.platform import PlatformClient
from hud.utils.validation import validation_problems

from .hosted import hosted_rollout
from .job import Job, job_enter
from .platform_row import PlatformRow
from .run import configured, rollout, timed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    from hud.types.agent import Agent
    from hud.types.runtime import Provider, RuntimeConfig
    from hud.types.trace import Trace

logger = logging.getLogger("hud.eval.taskset")


def taskset_id_for(platform: PlatformClient, name_or_id: str) -> str | None:
    """The id of the platform taskset with this id or name; None when no taskset has the name."""
    try:
        return str(uuid.UUID(name_or_id))
    except ValueError:
        pass
    items = platform.get("/tasksets", params={"name": name_or_id, "limit": 2})["items"]
    if len(items) > 1:
        ids = " and ".join(item["id"] for item in items)
        raise ValueError(
            f"Taskset name {name_or_id!r} matches more than one taskset, including {ids}; "
            "pass the taskset id instead."
        )
    return items[0]["id"] if items else None


def _with_task_paths(task: Task, convert: Callable[[Path], Path]) -> Task:
    changes: dict[str, RuntimeConfig | Task] = {}
    if task.runtime_config is not None:
        changes["runtime_config"] = with_paths(task.runtime_config, convert)
    if task.verifier is not None:
        changes["verifier"] = _with_task_paths(task.verifier, convert)
    return task.model_copy(update=changes)


class Taskset:
    """A named, ordered collection of tasks, keyed by slug."""

    def __init__(
        self,
        name: str | None = None,
        tasks: Iterable[Task] = (),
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
        self.tasks: dict[str, Task] = {task.slug: task for task in rows}

    @classmethod
    def from_file(cls, path: str | Path) -> Taskset:
        """The rows of a JSON or JSONL file, or the ``tasks`` of a Python file or a directory's."""
        source = Path(path)
        if source.suffix == ".py" or source.is_dir():
            source = source.resolve()
            found: dict[int, Task] = {}
            for module in iter_modules(source):
                tasks = getattr(module, "tasks", None)
                if tasks is None or isinstance(tasks, ModuleType):
                    continue
                if not isinstance(tasks, Taskset | list) or not all(
                    isinstance(task, Task) for task in tasks
                ):
                    raise ValueError(
                        f"{module.__file__}: `tasks` is not a list of tasks or a Taskset"
                    )
                if isinstance(tasks, Taskset) and source.is_file():
                    return tasks
                found.update((id(task), task) for task in tasks)
            if not found:
                raise ValueError(
                    f"{source}: no tasks; list them in a variable `tasks`, a list or a Taskset"
                )
            return cls(source.stem if source.is_file() else source.name, found.values())
        if source.suffix not in (".json", ".jsonl"):
            raise ValueError(f"unsupported taskset source: {source}")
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
                task = HudTask.model_validate(entry)
            except ValidationError as exc:
                raise ValueError(f"{source}: task {number}: {validation_problems(exc)}") from exc
            rows.append(_with_task_paths(task, lambda path: (base / path).resolve()))
        return cls(source.stem, rows)

    @classmethod
    def from_api(cls, name: str) -> Taskset:
        """Load a platform taskset by name or id."""
        platform = PlatformClient.from_settings()
        taskset_id = taskset_id_for(platform, name)
        if taskset_id is None:
            raise ValueError(f"taskset not found: {name}")
        try:
            export = platform.get(f"/tasksets/{taskset_id}/export")
        except HudRequestError as exc:
            if exc.status_code == 404:
                raise ValueError(f"taskset not found: {name}") from exc
            raise
        tasks = [PlatformRow.model_validate(row).task() for row in export["tasks"]]
        return cls(export["name"], tasks, taskset_id=taskset_id)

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

    def __iter__(self) -> Iterator[Task]:
        return iter(self.tasks.values())

    def __getitem__(self, slug: str) -> Task:
        return self.tasks[slug]

    def items(self) -> Iterator[tuple[str, Task]]:
        return iter(self.tasks.items())

    def filter(self, slugs: Iterable[str]) -> Taskset:
        selected = set(slugs)
        return Taskset(
            self.name,
            (task for slug, task in self.tasks.items() if slug in selected),
            taskset_id=self.taskset_id,
        )

    def exclude(self, slugs: Iterable[str]) -> Taskset:
        return self.filter(self.tasks.keys() - set(slugs))

    def environment_names(self) -> set[str]:
        """The HUD environments this taskset's rows and verifiers come from."""
        return {
            row.env for task in self for row in (task, task.verifier) if isinstance(row, HudTask)
        }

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
