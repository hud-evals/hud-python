from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, with_config
from typing_extensions import TypedDict

from hud.environment.task import HudTask
from hud.eval.platform_row import PlatformRow
from hud.eval.taskset import taskset_id_for
from hud.utils.exceptions import HudRequestError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from hud.eval.taskset import Taskset
    from hud.types.task import Task
    from hud.utils.platform import PlatformClient


@with_config(ConfigDict(extra="allow"))
class TaskUploadResult(TypedDict):
    """What ``POST /tasks/upload`` did, with every other field of its reply."""

    taskset_id: str
    tasks_created: int
    tasks_updated: int


@dataclass(slots=True)
class SyncPlan:
    to_create: list[HudTask] = field(default_factory=list)
    to_update: list[HudTask] = field(default_factory=list)
    unchanged: list[HudTask] = field(default_factory=list)
    remote_only: list[Task] = field(default_factory=list)
    taskset_name: str = ""

    @property
    def to_apply(self) -> list[HudTask]:
        return [*self.to_create, *self.to_update]

    def summary(self) -> str:
        lines = [f"Sync plan for '{self.taskset_name or 'taskset'}'"]
        lines.append(f"  Create: {len(self.to_create)}")
        lines.append(f"  Update: {len(self.to_update)}")
        lines.append(f"  Unchanged: {len(self.unchanged)}")
        lines.append(f"  Remote-only: {len(self.remote_only)}")
        return "\n".join(lines)


def diff(local: Sequence[HudTask], remote: Taskset) -> SyncPlan:
    """Classify local tasks against a remote taskset: matched by slug, compared by content."""
    remote_by_slug = dict(remote.tasks)
    to_create: list[HudTask] = []
    to_update: list[HudTask] = []
    unchanged: list[HudTask] = []

    for task in local:
        existing = remote_by_slug.pop(task.slug, None)
        if existing is None:
            to_create.append(task)
            continue
        local_row, remote_row = (
            json.dumps(row.model_dump(mode="json"), sort_keys=True) for row in (task, existing)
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
    taskset_id: str | None = None,
) -> TaskUploadResult:
    """Upload tasks to a platform taskset, creating it if needed."""
    payload: dict[str, Any] = {
        "taskset_name": name,
        "tasks": [task_upload_payload(task) for task in tasks],
    }
    if project_id:
        payload["project_id"] = project_id
    if taskset_id:
        payload["taskset_id"] = taskset_id
    return platform.post("/tasks/upload", TaskUploadResult, json=payload)


def hud_rows(taskset: Taskset) -> list[HudTask]:
    """The taskset's rows, all of them HUD environment rows, which the CLI and the platform take."""
    rows = [task for task in taskset if isinstance(task, HudTask)]
    if len(rows) < len(taskset):
        other = next(task for task in taskset if not isinstance(task, HudTask))
        raise ValueError(
            f"task {other.slug!r} is a {type(other).__name__}, not a HUD environment row; the "
            "CLI and the platform take HUD rows, so run it from Python with hud.rollout or "
            "Taskset.run"
        )
    return rows


def task_upload_payload(task: HudTask) -> dict[str, Any]:
    row = PlatformRow.of(task).model_dump(mode="json", exclude_none=True)
    return {
        "name": row.pop("slug"),
        "env": {"name": row.pop("env")},
        "task_id": row.pop("id"),
        **row,
    }


class TasksetRecord(BaseModel):
    """A taskset as ``GET /tasksets/{id}`` and ``POST /tasksets`` return it."""

    id: uuid.UUID
    name: str
    project_id: uuid.UUID | None = None
    can_edit: bool = False


def find_taskset(platform: PlatformClient, name_or_id: str) -> TasksetRecord | None:
    taskset_id = taskset_id_for(platform, name_or_id)
    if taskset_id is None:
        return None
    try:
        return platform.get(f"/tasksets/{taskset_id}", TasksetRecord)
    except HudRequestError as exc:
        if exc.status_code == 404:
            return None
        raise
