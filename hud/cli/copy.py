"""``hud copy``: copy a taskset's tasks into another taskset on the platform."""

from __future__ import annotations

import uuid
from typing import Any

import typer
from pydantic import BaseModel, ConfigDict
from rich.table import Table

from hud.cli import AuthScope, CliError, DirectoryState, Result
from hud.cli.project import PROJECT_OPTION_HELP, Placement
from hud.cli.tasksets import TasksetRecord, find_taskset
from hud.settings import settings
from hud.utils.exceptions import HudRequestError
from hud.utils.hud_console import HUDConsole
from hud.utils.naming import normalize_environment_name
from hud.utils.platform import Page, PlatformClient
from hud.utils.requests import make_request_sync

hud_console = HUDConsole()

_PAGE_LIMIT = 1000
_COPY_BATCH = 500


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _TaskRow(_Record):
    id: str
    name: str
    external_id: str | None = None


class _Copied(_Record):
    source_task_id: str
    task_id: str
    external_id: str | None = None


class _Failure(_Record):
    task_id: str
    code: str
    reason: str
    external_id: str | None = None


class _Environment(_Record):
    source_registry_id: str
    registry_id: str


class _CopyReply(_Record):
    copied: list[_Copied] = []
    failures: list[_Failure] = []
    environments: list[_Environment] = []
    traces_copied: int = 0
    comments_copied: int = 0


def copy_command(
    source: str = typer.Argument(..., help="Taskset name or ID to copy tasks from"),
    target: str = typer.Option(
        ...,
        "--to",
        help="Taskset name or ID to copy into; a name no taskset has creates one",
    ),
    task_refs: list[str] = typer.Option(
        [], "--task", "-t", help="Slug or ID of a task to copy (repeatable); default: every task"
    ),
    runs: bool = typer.Option(False, "--runs", help="Also copy the runs of each task"),
    comments: bool = typer.Option(False, "--comments", help="Also copy each task's comments"),
    review_state: bool = typer.Option(
        False, "--review-state", help="Keep each task's review state, recorded as your decision"
    ),
    number_duplicates: bool = typer.Option(
        False,
        "--number-duplicates",
        help="Copy a task whose slug the target already has under a numbered slug, not skip it",
    ),
    project: str | None = typer.Option(
        None, "--project", help=f"For a taskset --to creates: {PROJECT_OPTION_HELP}"
    ),
) -> Any:
    """Copy tasks from one platform taskset into another.

    Each task is copied at its latest version. A task on an environment private
    to another Project brings its own copy of that environment into the target's
    Project, which needs edit access to the environment. Tasks the platform
    refuses (a slug the target already has, no access, another team) are listed
    with the reason, the rest are copied, and the command then exits 1.

    Examples:
        hud copy tb2 --to tb2-hard                     # every task, into tb2-hard
        hud copy tb2 --to tb2-hard -t fix-bug -t add-test
        hud copy tb2 --to tb2-hard --runs --comments --number-duplicates
        hud copy tb2 --to <taskset-id> --json
    """
    platform = PlatformClient.from_settings()
    origin = find_taskset(platform, source)
    if origin is None:
        raise CliError("not_found", f"Taskset not found: {source}", input={"taskset": source})
    tasks = _selected_tasks(platform, origin, task_refs)
    destination, created = _target(platform, target, project=project, origin=origin)

    reply = _CopyReply()
    for start in range(0, len(tasks), _COPY_BATCH):
        batch = tasks[start : start + _COPY_BATCH]
        payload = {
            "task_ids": [task.id for task in batch],
            "target_taskset_id": str(destination.id),
            "include_traces": runs,
            "include_comments": comments,
            "include_review_state": review_state,
            "on_slug_conflict": "suffix" if number_duplicates else "fail",
        }
        try:
            batch_reply = make_request_sync(
                "POST",
                platform.url("/tasks/copy"),
                json=payload,
                api_key=platform.api_key,
                max_retries=0,
                reply=_CopyReply,
            )
        except HudRequestError as exc:
            if reply.copied:
                hud_console.warning(
                    f"Copied {_count(len(reply.copied), 'task')} into {destination.name} before "
                    f"a request failed; {_count(len(tasks) - start, 'task')} not attempted."
                )
            raise CliError.from_http(exc, input={"taskset": source, "to": target}) from exc
        reply = _CopyReply(
            copied=[*reply.copied, *batch_reply.copied],
            failures=[*reply.failures, *batch_reply.failures],
            environments=[*reply.environments, *batch_reply.environments],
            traces_copied=reply.traces_copied + batch_reply.traces_copied,
            comments_copied=reply.comments_copied + batch_reply.comments_copied,
        )

    _print_failures(reply.failures, tasks)
    extras = [
        _count(count, noun)
        for count, noun in (
            (reply.traces_copied, "run"),
            (reply.comments_copied, "comment"),
            (len(reply.environments), "environment"),
        )
        if count
    ]
    summary = f"Copied {len(reply.copied)} of {_count(len(tasks), 'task')} into {destination.name}"
    if extras:
        summary += f" with {', '.join(extras)}"
    (hud_console.success if reply.copied else hud_console.error)(summary)
    hud_console.info(f"  {settings.hud_web_url.rstrip('/')}/tasksets/{destination.id}")
    result = {
        "taskset_id": str(destination.id),
        "taskset": destination.name,
        "created": created,
        **reply.model_dump(mode="json"),
    }
    return Result(result) if reply.failures else result


def _selected_tasks(
    platform: PlatformClient, origin: TasksetRecord, task_refs: list[str]
) -> list[_TaskRow]:
    tasks: list[_TaskRow] = []
    while True:
        page = platform.get(
            f"/tasksets/{origin.id}/tasks",
            Page[_TaskRow],
            params={"limit": _PAGE_LIMIT, "offset": len(tasks)},
        )
        tasks.extend(page.items)
        if not page.items or len(tasks) >= page.total:
            break
    if task_refs:
        wanted = dict.fromkeys(task_refs)
        tasks = [task for task in tasks if wanted.keys() & {task.id, task.external_id}]
        missing = [ref for ref in wanted if not any(ref in (t.id, t.external_id) for t in tasks)]
        if missing:
            raise CliError(
                "not_found",
                f"Taskset {origin.name!r} has no task {', '.join(map(repr, missing))}.",
                input={"taskset": str(origin.id), "task": missing},
            )
    if not tasks:
        raise CliError(
            "not_found", f"Taskset {origin.name!r} has no tasks.", input={"taskset": str(origin.id)}
        )
    return tasks


def _target(
    platform: PlatformClient, target: str, *, project: str | None, origin: TasksetRecord
) -> tuple[TasksetRecord, bool]:
    """The taskset ``--to`` names and whether it was created; a name no taskset has is created."""
    try:
        target_id: uuid.UUID | None = uuid.UUID(target)
    except ValueError:
        target_id = None
    ref = str(target_id) if target_id else normalize_environment_name(target, default="")
    if not ref:
        raise CliError("usage", f"{target!r} cannot name a taskset.", input={"to": target})
    record = find_taskset(platform, ref)
    if record is None:
        if target_id is not None:
            raise CliError("not_found", f"Taskset not found: {target}", input={"to": target})
        link = DirectoryState(AuthScope.resolve(platform)).load()
        placement = Placement.resolve(platform, link, flag=project)
        placement.require_writable()
        created = platform.post(
            "/tasksets", TasksetRecord, json={"name": ref, "project_id": placement.project_id}
        )
        hud_console.info(f"Created taskset {created.name} in {placement.label}")
        return created, True
    if record.id == origin.id:
        raise CliError("usage", "The tasks are already in that taskset.", input={"to": target})
    if not record.can_edit:
        raise CliError(
            "permission_denied",
            f"You cannot edit taskset {record.name!r}, so nothing can be copied into it.",
            input={"to": target},
        )
    if project is not None:
        raise CliError(
            "usage",
            f"Taskset {record.name!r} already exists; "
            "--project only places a taskset --to creates.",
            input={"to": target, "project": project},
        )
    return record, False


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _print_failures(failures: list[_Failure], tasks: list[_TaskRow]) -> None:
    if not failures:
        return
    names = {task.id: task.external_id or task.name for task in tasks}
    table = Table(title="Not copied", title_justify="left")
    table.add_column("Task", style="cyan")
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Reason")
    for failure in failures:
        name = failure.external_id or names.get(failure.task_id, "")
        table.add_row(name, failure.task_id, failure.reason)
    hud_console.stdout.print(table)
