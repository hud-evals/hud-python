from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hud.environment.task import HudTask
from hud.runtime.hosted import HostedRuntime
from hud.telemetry import flush
from hud.types.task import Task
from hud.utils.exceptions import HudRequestError
from hud.utils.modules import iter_modules
from hud.utils.platform import PlatformClient

from .hosted import PlatformRow, hosted_rollout
from .job import Job, job_enter
from .run import rollout, validate_rollout_timeouts

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from hud.agents.base import Agent
    from hud.types.runtime import Provider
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


def _job_name(taskset_name: str, tasks: list[Task], group: int) -> str:
    suffix = f" ({group} times)" if group > 1 else ""
    if len(tasks) == 1:
        return f"{tasks[0].slug}{suffix}"
    return f"{taskset_name} ({len(tasks)} tasks){suffix}"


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
        self.tasks: dict[str, Task] = self._index_by_slug(list(tasks))

    @classmethod
    def from_file(cls, path: str | Path) -> Taskset:
        """Load a taskset from Python source, a directory, or JSON/JSONL rows."""
        source = Path(path)
        if source.suffix in {".json", ".jsonl"}:
            return cls(source.stem, cls._load_tasks_json(source))
        if source.suffix == ".py" or source.is_dir():
            return cls.from_module(source)
        raise ValueError(f"unsupported taskset source: {source}")

    @classmethod
    def from_module(cls, source: str | Path) -> Taskset:
        path = Path(source).resolve()
        found = {id(task): task for module in iter_modules(path) for task in module_tasks(module)}
        return cls(path.stem if path.is_file() else path.name, found.values())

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
        context = {"base_path": target.parent.resolve()}
        data = [task.model_dump(mode="json", exclude_none=True, context=context) for task in self]

        if target.suffix == ".json":
            target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        else:
            lines = (json.dumps(entry) for entry in data)
            target.write_text("\n".join(lines) + ("\n" if data else ""), encoding="utf-8")
        return target

    @staticmethod
    def _load_tasks_json(path: Path) -> list[HudTask]:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            entries = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            if isinstance(data, dict):
                entries = [data]
            elif isinstance(data, list):
                entries = data
            else:
                raise ValueError(f"{path}: expected a JSON object, list, or JSONL file")

        tasks: list[HudTask] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: each task entry must be an object")
            tasks.append(
                HudTask.model_validate(entry, context={"base_path": path.parent.resolve()})
            )
        return tasks

    @staticmethod
    def _index_by_slug(tasks: list[Task]) -> dict[str, Task]:
        rows: dict[str, list[Task]] = {}
        for task in tasks:
            rows.setdefault(task.slug, []).append(task)
        duplicates = [
            f"{slug} ({len(same)} rows)" for slug, same in sorted(rows.items()) if len(same) > 1
        ]
        if duplicates:
            raise ValueError(
                f"duplicate task slugs: {'; '.join(duplicates)}. Give each row its own slug="
            )
        return {slug: same[0] for slug, same in rows.items()}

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
        excluded = set(slugs)
        return Taskset(
            self.name,
            (task for slug, task in self.tasks.items() if slug not in excluded),
            taskset_id=self.taskset_id,
        )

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
        rollout_timeout: float | None = None,
    ) -> Job:
        if max_concurrent is not None and max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

        task_list = list(self)
        group = (job.group if job else 1) if group is None else group
        if group < 1:
            raise ValueError("group must be >= 1")

        hosted_rows: list[HudTask] = []
        if isinstance(runtime, HostedRuntime):
            hosted_rows = [task for task in task_list if isinstance(task, HudTask)]
            if len(hosted_rows) < len(task_list):
                other = next(task for task in task_list if not isinstance(task, HudTask))
                raise ValueError(
                    f"hosted execution runs HUD environment rows; {other.slug!r} is a "
                    f"{type(other).__name__}"
                )
        for task in task_list:
            validate_rollout_timeouts(task, agent, rollout_timeout)

        expanded: list[tuple[int, str]] = []
        for index in range(len(task_list)):
            group_id = uuid.uuid4().hex
            expanded.extend((index, group_id) for _ in range(group))

        if job is None:
            job = Job(
                name=_job_name(self.name, task_list, group),
                group=group,
                taskset_id=self.taskset_id,
            )
        await job_enter(job.id, name=job.name, group=job.group, taskset_id=job.taskset_id)
        job_id = job.id
        limit = asyncio.Semaphore(max_concurrent) if max_concurrent else contextlib.nullcontext()

        async def _one(index: int, group_id: str) -> Trace:
            async with limit:
                if isinstance(runtime, HostedRuntime):
                    return await hosted_rollout(
                        runtime,
                        hosted_rows[index],
                        agent,
                        job_id=job_id,
                        group_id=group_id,
                        rollout_timeout=rollout_timeout,
                    )
                return await rollout(
                    task_list[index],
                    agent,
                    runtime=runtime,
                    job_id=job_id,
                    group_id=group_id,
                    rollout_timeout=rollout_timeout,
                )

        logger.info(
            "running %d rollouts (%d tasks x %d group)%s",
            len(expanded),
            len(task_list),
            group,
            f", max_concurrent={max_concurrent}" if max_concurrent else "",
        )
        async with contextlib.AsyncExitStack() as stack:
            if isinstance(runtime, contextlib.AbstractAsyncContextManager):
                await stack.enter_async_context(runtime)
            traces = await asyncio.gather(*(_one(index, gid) for index, gid in expanded))
        job.traces.extend(traces)
        if not await asyncio.to_thread(flush, timeout=120.0):
            logger.warning("telemetry flush did not fully drain within 120s; some spans may lag")
        return job


def module_tasks(module: Any) -> list[Task]:
    tasks: list[Task] = []
    for name in dir(module):
        if name.startswith("_"):
            continue
        value = getattr(module, name, None)
        if isinstance(value, Task):
            tasks.append(value)
        elif isinstance(value, Taskset):
            tasks.extend(value)
        elif isinstance(value, list | tuple):
            tasks.extend(item for item in value if isinstance(item, Task))
    return tasks
