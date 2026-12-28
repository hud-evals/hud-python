"""``hud copy``: copy a taskset's tasks into another taskset on the platform."""

from __future__ import annotations

import uuid
from typing import Any

import typer
from pydantic import BaseModel, ConfigDict
from rich.table import Table

from hud.cli import CLI, AuthScope, CliError, DirectoryState, Result
from hud.cli.project import PROJECT_OPTION_HELP, Placement
from hud.cli.tasksets import TasksetRecord, find_taskset
from hud.settings import settings
from hud.utils.exceptions import HudNetworkError, HudRequestError, HudTimeoutError
from hud.utils.hud_console import HUDConsole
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
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompts (required in non-interactive terminals).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the planned action without making changes."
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
        hud copy tb2 --to tb2-hard --dry-run           # show the plan only
        hud copy tb2 --to <taskset-id> --yes --json
    """
    platform = PlatformClient.from_settings()
    origin = find_taskset(platform, source)
    if origin is None:
        raise CliError("not_found", f"Taskset not found: {source}", input={"taskset": source})
    tasks = _selected_tasks(platform, origin, task_refs)
    existing, placement = _target(platform, target, project=project, origin=origin)

    plan = {
        "source": origin.name,
        "source_id": str(origin.id),
        "target": existing.name if existing else target,
        "target_id": str(existing.id) if existing else None,
        "create_target": existing is None,
        "task_count": len(tasks),
    }
    if existing is not None:
        into = f"{existing.name} ({existing.id})"
    else:
        assert placement is not None
        into = f"{target} (new, in {placement.label})"
    hud_console.key_value_table({"From": origin.name, "Into": into, "Tasks": str(len(tasks))})
    if dry_run:
        hud_console.info("--dry-run: no changes made")
        return {**plan, "dry_run": True, "action": "copy_tasks"}
    CLI.confirm_or_abort(f"Copy {_count(len(tasks), 'task')}?", yes=yes, default=False)

    if placement is not None:
        destination = platform.post(
            "/tasksets", TasksetRecord, json={"name": target, "project_id": placement.project_id}
        )
        hud_console.info(f"Created taskset {destination.name}")
    else:
        assert existing is not None
        destination = existing
    link = f"{settings.hud_web_url.rstrip('/')}/tasksets/{destination.id}"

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
        except (HudRequestError, HudNetworkError, HudTimeoutError) as exc:
            raise _halted(
                exc,
                destination=destination,
                copied=len(reply.copied),
                failed=len(batch),
                not_attempted=len(tasks) - start - len(batch),
                link=link,
            ) from exc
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
    hud_console.info(f"  {link}")
    result = {
        **plan,
        "target": destination.name,
        "target_id": str(destination.id),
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
        wanted = set(task_refs)
        tasks = [task for task in tasks if wanted & {task.id, task.name, task.external_id}]
        found = {ref for task in tasks for ref in (task.id, task.name, task.external_id)}
        missing = [ref for ref in dict.fromkeys(task_refs) if ref not in found]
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
) -> tuple[TasksetRecord | None, Placement | None]:
    """The existing taskset ``--to`` names, or the Project a new one would go to."""
    record = find_taskset(platform, target)
    if record is None:
        try:
            uuid.UUID(target)
        except ValueError:
            link = DirectoryState(AuthScope.resolve(platform)).load()
            placement = Placement.resolve(platform, link, flag=project)
            placement.require_writable()
            return None, placement
        raise CliError("not_found", f"Taskset not found: {target}", input={"to": target})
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
    return record, None


def _halted(
    exc: HudRequestError | HudNetworkError | HudTimeoutError,
    *,
    destination: TasksetRecord,
    copied: int,
    failed: int,
    not_attempted: int,
    link: str,
) -> CliError:
    """The error for a copy request that failed, after saying what was and was not copied."""
    status = exc.status_code if isinstance(exc, HudRequestError) else None
    unknown = status is None or not 400 <= status < 500
    if copied or unknown or not_attempted:
        lines = [
            f"Copied {_count(copied, 'task')} into {destination.name} before a request failed."
        ]
        if unknown:
            lines.append(
                f"Whether the {_count(failed, 'task')} in the failed request were copied "
                "is unknown."
            )
        else:
            lines.append(f"The failed request copied none of its {_count(failed, 'task')}.")
        if not_attempted:
            lines.append(f"{_count(not_attempted, 'task')} not attempted.")
        hud_console.warning(" ".join(lines))
    input = {"to": str(destination.id)}
    error = (
        CliError.from_http(exc, input=input)
        if isinstance(exc, HudRequestError)
        else CliError("failure", str(exc), input=input)
    )
    error.suggestion = f"Open {link} to see which tasks were copied before copying the rest."
    return error


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _print_failures(failures: list[_Failure], tasks: list[_TaskRow]) -> None:
    if not failures:
        return
    names = {task.id: task.name for task in tasks}
    table = Table(title="Not copied", title_justify="left")
    table.add_column("Task", style="cyan")
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Reason")
    for failure in failures:
        name = names.get(failure.task_id) or failure.external_id or ""
        table.add_row(name, failure.task_id, failure.reason)
    hud_console.stdout.print(table)
