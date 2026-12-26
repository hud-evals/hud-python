"""Task collections and the scheduler that runs them."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hud.runtime.core import resolve_runtime_config
from hud.runtime.docker import DockerRuntime
from hud.runtime.hosted import HostedRuntime
from hud.runtime.hud import HUDRuntime
from hud.runtime.local import LocalRuntime
from hud.telemetry.exporter import flush
from hud.utils.deprecation import warn_deprecated, warn_outside_hud
from hud.utils.exceptions import HudRequestError
from hud.utils.modules import iter_modules
from hud.utils.platform import PlatformClient

from .hosted import hosted_rollout
from .job import Job, job_enter
from .run import rollout, validate_rollout_timeouts
from .task import Task

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from contextlib import AbstractAsyncContextManager

    from hud.agents.base import Agent
    from hud.runtime.core import Provider, Runtime, RuntimeConfig
    from hud.types import Trace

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


def _is_container_row(task: Task) -> bool:
    config = task.runtime_config
    return config is not None and (config.image is not None or config.compose is not None)


def _job_name(taskset_name: str, tasks: list[Task], group: int) -> str:
    suffix = f" ({group} times)" if group > 1 else ""
    if len(tasks) == 1:
        return f"{tasks[0].id}{suffix}"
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
        modules = list(iter_modules(path))
        found = {id(task): task for module in modules for task in module_tasks(module)}
        unread = set(found)
        for module in modules:
            listed = getattr(module, "tasks", None)
            if isinstance(listed, list | Taskset):
                unread -= {id(task) for task in listed}
        if unread:
            warn_deprecated(
                f"Reading tasks from outside the list `tasks` ({len(unread)} in {path})",
                "put every task in the list `tasks`",
            )
        return cls(path.stem if path.is_file() else path.name, found.values())

    @classmethod
    def from_api(cls, name: str) -> Taskset:
        """Load a platform taskset by name or id."""
        warn_outside_hud(
            "`Taskset.from_api`",
            "export the taskset with `hud sync tasks <name> --export tasks.json` and load that "
            "file with `Taskset.from_file`",
        )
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
        tasks = [
            Task.model_validate(
                {
                    "env": row.get("env"),
                    "id": row.get("scenario"),
                    "args": row.get("args") or {},
                    "slug": row.get("name"),
                    "validation": row.get("validation"),
                    "agent_config": row.get("agent_config"),
                    "columns": row.get("columns"),
                    "runtime_config": row.get("runtime_config"),
                    "verifier": row.get("verifier"),
                }
            )
            for row in export["tasks"]
        ]
        return cls(export["name"], tasks, taskset_id=taskset_id)

    def to_file(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix not in (".json", ".jsonl"):
            raise ValueError(
                f"unsupported taskset export format: {target.suffix}; use .json or .jsonl"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        context = {"base_path": target.parent.resolve()}
        # None fields are omitted; defaults restore them on load.
        data = [task.model_dump(mode="json", exclude_none=True, context=context) for task in self]

        if target.suffix == ".json":
            target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        else:
            lines = (json.dumps(entry) for entry in data)
            target.write_text("\n".join(lines) + ("\n" if data else ""), encoding="utf-8")
        return target

    @staticmethod
    def _load_tasks_json(path: Path) -> list[Task]:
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

        tasks: list[Task] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: each task entry must be an object")
            tasks.append(Task.model_validate(entry, context={"base_path": path.parent.resolve()}))
        return tasks

    @staticmethod
    def _index_by_slug(tasks: list[Task]) -> dict[str, Task]:
        rows: dict[str, list[Task]] = {}
        for task in tasks:
            rows.setdefault(task.slug, []).append(task)
        duplicates = [
            f"{slug} ({', '.join(f'{task.env}/{task.id}' for task in same)})"
            for slug, same in sorted(rows.items())
            if len(same) > 1
        ]
        if duplicates:
            # The default slug leaves out the env, so the same template and args in
            # two envs collide.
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
        return {task.env for task in self} | {
            task.verifier.env for task in self if task.verifier is not None
        }

    def _resolve_placement(self) -> Provider:
        """Pick the provider for this taskset's rows.

        A platform taskset runs on HUD; otherwise image or Compose rows run under Docker
        and rows an env minted run against that env. Any other row raises ``ValueError``.
        """
        if self.taskset_id is not None:
            return HUDRuntime()
        rows = list(self)
        # A verifier sharing its task's host is placed with that task, not on its own.
        rows.extend(
            task.verifier
            for task in self
            if task.verifier is not None and not task.shares_verifier_runtime
        )
        placeable = [_is_container_row(task) or task.environment is not None for task in rows]
        if not rows or not all(placeable):
            raise ValueError(
                "no placement: pass runtime= — "
                'SubprocessRuntime("env.py") (a source file), LocalRuntime(env) (a live env), '
                "LocalRuntime(build) (a (task) -> Environment constructor), Runtime(url) "
                "(a served host), or HUDRuntime() (your deployed env)"
            )
        docker = DockerRuntime()
        live: dict[int, LocalRuntime] = {}
        for task in rows:
            if not _is_container_row(task) and id(task.environment) not in live:
                assert task.environment is not None
                live[id(task.environment)] = LocalRuntime(task.environment)

        def place(task: Task) -> AbstractAsyncContextManager[Runtime]:
            return docker(task) if _is_container_row(task) else live[id(task.environment)](task)

        return place

    async def run(
        self,
        agent: Agent,
        *,
        runtime: Provider | HostedRuntime | None = None,
        group: int | None = None,
        max_concurrent: int | None = None,
        job: Job | None = None,
        rollout_timeout: float | None = None,
    ) -> Job:
        """Run each task ``group`` times and return the job holding their traces.

        Without ``runtime``, a platform taskset runs on HUD, image or Compose rows
        run under Docker, and rows made by a live environment run against it.
        ``job.traces`` is in task order with each task's repeats together.
        """
        if max_concurrent is not None and max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

        task_list = list(self)
        placement = runtime if runtime is not None or not task_list else self._resolve_placement()
        group = (job.group if job else 1) if group is None else group
        if group < 1:
            raise ValueError("group must be >= 1")

        def runtime_config(row: Task) -> RuntimeConfig | None:
            if isinstance(placement, HostedRuntime):
                return row.runtime_config
            assert placement is not None
            return resolve_runtime_config(placement, row)

        for task in task_list:
            validate_rollout_timeouts(
                task,
                agent,
                rollout_timeout,
                actor_runtime_config=runtime_config(task),
                verifier_runtime_config=(
                    runtime_config(task.verifier) if task.verifier is not None else None
                ),
            )

        # A task's repeats share a group_id (the GRPO group).
        expanded: list[tuple[Task, str]] = []
        for task in task_list:
            group_id = uuid.uuid4().hex
            expanded.extend((task, group_id) for _ in range(group))

        if job is None:
            job = Job(
                name=_job_name(self.name, task_list, group),
                group=group,
                taskset_id=self.taskset_id,
            )
        await job_enter(job.id, name=job.name, group=job.group, taskset_id=job.taskset_id)
        job_id = job.id
        limit = asyncio.Semaphore(max_concurrent) if max_concurrent else contextlib.nullcontext()

        async def _one(task: Task, group_id: str) -> Trace:
            assert placement is not None
            async with limit:
                if isinstance(placement, HostedRuntime):
                    return await hosted_rollout(
                        placement,
                        task,
                        agent,
                        job_id=job_id,
                        group_id=group_id,
                        rollout_timeout=rollout_timeout,
                    )
                return await rollout(
                    task,
                    agent,
                    runtime=placement,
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
            # A pooled placement such as Shared lives for this call unless already open.
            if isinstance(placement, contextlib.AbstractAsyncContextManager):
                await stack.enter_async_context(placement)
            traces = await asyncio.gather(*(_one(t, gid) for t, gid in expanded))
        job.traces.extend(traces)
        # flush waits for in-flight uploads; the timeout only caps a wedged network.
        if not await asyncio.to_thread(flush, timeout=120.0):
            logger.warning("telemetry flush did not fully drain within 120s; some spans may lag")
        return job


def module_tasks(module: Any) -> list[Task]:
    """The tasks a module declares: its public ``Task`` globals, ``Taskset`` members, and
    ``Task`` items of public lists and tuples, ordered by attribute name."""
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
