from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, with_config
from typing_extensions import TypedDict

from hud.cli import CliError
from hud.cli.platform_row import PlatformRow
from hud.eval.taskset import Taskset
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
    remote_only: list[PlatformRow]

    @property
    def to_apply(self) -> list[HudTask]:
        return [*self.to_create, *self.to_update]


def plan_sync(local: Taskset[HudTask], remote: Sequence[PlatformRow]) -> SyncPlan:
    """Classify local tasks against a taskset's rows: matched by slug, compared by content."""
    remote_by_slug = {row.slug: row for row in remote}
    to_create: list[HudTask] = []
    to_update: list[HudTask] = []
    unchanged: list[HudTask] = []

    for task in local:
        existing = remote_by_slug.pop(task.slug, None)
        if existing is None:
            to_create.append(task)
            continue
        local_row, remote_row = (
            json.dumps(row.model_dump(mode="json", exclude_none=True), sort_keys=True)
            for row in (PlatformRow.of(task), existing)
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
    )


async def upload_taskset(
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
        "tasks": [
            {
                "name": row.slug,
                "env": {"name": row.env},
                "task_id": row.id,
                **row.model_dump(mode="json", exclude_none=True, exclude={"slug", "env", "id"}),
            }
            for row in map(PlatformRow.of, tasks)
        ],
    }
    if project_id:
        payload["project_id"] = project_id
    if taskset_id:
        payload["taskset_id"] = str(taskset_id)
    return await platform.post("/tasks/upload", TaskUploadResult, json=payload)


class TasksetRecord(BaseModel):
    """A taskset as the platform lists, returns and creates it."""

    id: uuid.UUID
    name: str
    project_id: uuid.UUID | None = None
    can_edit: bool = False


async def find_taskset(platform: PlatformClient, name_or_id: str) -> TasksetRecord | None:
    """The platform taskset with this id or name, or ``None``."""
    try:
        taskset_id = uuid.UUID(name_or_id)
    except ValueError:
        taskset_id = None
    if taskset_id is None:
        found = await platform.get(
            "/tasksets", Page[TasksetRecord], params={"name": name_or_id, "limit": 2}
        )
        named = found.items
        if len(named) > 1:
            ids = " and ".join(str(taskset.id) for taskset in named)
            raise ValueError(
                f"Taskset name {name_or_id!r} matches more than one taskset, including {ids}; "
                "pass the taskset id instead."
            )
        return named[0] if named else None
    try:
        return await platform.get(f"/tasksets/{taskset_id}", TasksetRecord)
    except HudRequestError as exc:
        if exc.status_code == 404:
            raise CliError.from_http(
                exc, resource="Taskset", input={"taskset": name_or_id}
            ) from exc
        raise


async def get_taskset(platform: PlatformClient, name_or_id: str) -> TasksetRecord:
    """The platform taskset with this id or name, which must exist."""
    record = await find_taskset(platform, name_or_id)
    if record is None:
        raise CliError(
            "not_found", f"Taskset not found: {name_or_id}", input={"taskset": name_or_id}
        )
    return record


class TasksetExport(BaseModel):
    """A taskset's name and rows."""

    name: str
    tasks: list[PlatformRow]


async def download_taskset(platform: PlatformClient, name_or_id: str) -> Taskset[HudTask]:
    """The platform taskset with this id or name, with its tasks."""
    record = await get_taskset(platform, name_or_id)
    export = await platform.get(f"/tasksets/{record.id}/export", TasksetExport)
    return Taskset(export.name, [row.task() for row in export.tasks], taskset_id=str(record.id))
