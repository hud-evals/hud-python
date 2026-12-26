from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, with_config
from typing_extensions import TypedDict

from hud.cli import CliError
from hud.eval.platform_row import PlatformRow
from hud.eval.taskset import Taskset, hud_rows
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import Page

if TYPE_CHECKING:
    from collections.abc import Sequence

    from hud.environment.task import HudTask
    from hud.utils.platform import PlatformClient


@with_config(ConfigDict(extra="allow"))
class TaskUploadResult(TypedDict):
    """What ``POST /tasks/upload`` did, with every other field of its reply."""

    taskset_id: uuid.UUID
    tasks_created: int
    tasks_updated: int


@dataclass(slots=True)
class SyncPlan:
    to_create: list[HudTask]
    to_update: list[HudTask]
    unchanged: list[HudTask]
    remote_only: list[HudTask]
    taskset_name: str

    @property
    def to_apply(self) -> list[HudTask]:
        return [*self.to_create, *self.to_update]


def diff(local: Sequence[HudTask], remote: Taskset) -> SyncPlan:
    """Classify local tasks against a remote taskset: matched by slug, compared by content."""
    remote_by_slug = {task.slug: task for task in hud_rows(remote)}
    to_create: list[HudTask] = []
    to_update: list[HudTask] = []
    unchanged: list[HudTask] = []

    for task in local:
        existing = remote_by_slug.pop(task.slug, None)
        if existing is None:
            to_create.append(task)
            continue
        local_row, remote_row = (
            json.dumps(task_upload_payload(row), sort_keys=True) for row in (task, existing)
        )
        if local_row == remote_row:
            unchanged.append(task)
        else:
            to_update.append(task)

    return SyncPlan(
        to_create=to_create,
        to_update=to_update,
        unchanged=unchanged,
        remote_only=list(remote_by_slug.values()),
        taskset_name=remote.name,
    )


def upload_taskset(
    platform: PlatformClient,
    name: str,
    tasks: Sequence[HudTask],
    *,
    project_id: str | None = None,
    taskset_id: uuid.UUID | None = None,
) -> TaskUploadResult:
    """Upload tasks to a platform taskset, creating it if needed."""
    payload: dict[str, Any] = {
        "taskset_name": name,
        "tasks": [task_upload_payload(task) for task in tasks],
    }
    if project_id:
        payload["project_id"] = project_id
    if taskset_id:
        payload["taskset_id"] = str(taskset_id)
    return platform.post("/tasks/upload", TaskUploadResult, json=payload)


def task_upload_payload(task: HudTask) -> dict[str, Any]:
    row = PlatformRow.of(task)
    if isinstance((row.agent_config or {}).get("system_prompt"), dict):
        raise CliError(
            "usage",
            f"task {task.slug!r} replaces the agent's system prompt, which the platform "
            "cannot store.",
            suggestion="Drop replace from the row's system_prompt to add to the agent's own, or "
            "set the replacement on the agent with hud eval --config.",
        )
    fields = row.model_dump(mode="json", exclude_none=True)
    return {
        "name": fields.pop("slug"),
        "env": {"name": fields.pop("env")},
        "task_id": fields.pop("id"),
        **fields,
    }


class TasksetRecord(BaseModel):
    """A taskset as the platform lists, returns and creates it."""

    id: uuid.UUID
    name: str
    project_id: uuid.UUID | None = None
    can_edit: bool = False


def find_taskset(platform: PlatformClient, name_or_id: str) -> TasksetRecord | None:
    """The platform taskset with this id or name; ``None`` when no taskset has the name yet."""
    try:
        taskset_id = uuid.UUID(name_or_id)
    except ValueError:
        taskset_id = None
    if taskset_id is None:
        named = platform.get(
            "/tasksets", Page[TasksetRecord], params={"name": name_or_id, "limit": 2}
        ).items
        if len(named) > 1:
            ids = " and ".join(str(taskset.id) for taskset in named)
            raise ValueError(
                f"Taskset name {name_or_id!r} matches more than one taskset, including {ids}; "
                "pass the taskset id instead."
            )
        return named[0] if named else None
    try:
        return platform.get(f"/tasksets/{taskset_id}", TasksetRecord)
    except HudRequestError as exc:
        if exc.status_code == 404:
            raise _not_found(name_or_id) from exc
        raise


def get_taskset(platform: PlatformClient, name_or_id: str) -> TasksetRecord:
    """The platform taskset with this id or name, which must exist."""
    record = find_taskset(platform, name_or_id)
    if record is None:
        raise _not_found(name_or_id)
    return record


def _not_found(name_or_id: str) -> CliError:
    return CliError("not_found", f"Taskset not found: {name_or_id}", input={"taskset": name_or_id})


class TasksetExport(BaseModel):
    """A taskset's rows as ``GET /tasksets/{id}/export`` returns them."""

    name: str
    tasks: list[PlatformRow]


def download_taskset(platform: PlatformClient, taskset_id: uuid.UUID) -> Taskset:
    """The platform taskset with this id, and every row of it."""
    export = platform.get(f"/tasksets/{taskset_id}/export", TasksetExport)
    return Taskset(export.name, [row.task() for row in export.tasks], taskset_id=str(taskset_id))
