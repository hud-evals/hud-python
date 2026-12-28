from __future__ import annotations

import uuid
from typing import Any, TypeVar

import typer
from pydantic import BaseModel, ConfigDict
from rich.table import Table

from hud.cli import CLI, AuthScope, CliError, DirectoryState, Result, map_exception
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
_ALL = "all"


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


_R = TypeVar("_R", bound=_Record)


class _TaskRow(_Record):
    id: str
    name: str
    external_id: str | None = None
    latest_version_id: str | None = None


class _TraceRow(_Record):
    id: str
    task_version_id: str | None = None


class _CopyReply(_Record):
    copied: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    environments: list[dict[str, Any]] = []
    traces_copied: int = 0
    comments_copied: int = 0


def copy_command(
    source: str = typer.Argument(..., help="Taskset name or ID to copy from"),
    target: str = typer.Argument(
        ..., help="Taskset name or ID to copy into; a name no taskset has creates one"
    ),
    task_refs: list[str] = typer.Option(
        [], "--task", "-t", help="Slug or ID of a task to copy (repeatable); default: every task"
    ),
    rollout_ids: list[str] = typer.Option(
        [],
        "--rollout",
        "-r",
        help="Rollout (trace) ID to copy along with its task (repeatable), "
        "or 'all' for every rollout of each copied task",
    ),
    jobs: list[str] = typer.Option(
        [], "--job", "-j", help="Job ID whose rollouts of the copied tasks to copy (repeatable)"
    ),
    comments: bool = typer.Option(False, "--comments", help="Copy each task's comments"),
    review_state: bool = typer.Option(
        False, "--review-state", help="Keep each task's review state, recorded as your decision"
    ),
    number_duplicates: bool = typer.Option(
        False,
        "--number-duplicates",
        help="Copy a task whose slug the target already has under a numbered slug, not skip it",
    ),
    project: str | None = typer.Option(
        None, "--project", help=f"For a target this command creates: {PROJECT_OPTION_HELP}"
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
    """Copy tasks, and chosen rollouts, from one platform taskset into another.

    Each task is copied at its latest version, so only rollouts on that version
    can come along: --rollout picks them one by one, --job picks a job's
    rollouts of the copied tasks, and --rollout all takes all of them. A task on
    an environment private to another Project brings its own copy of that
    environment into the target's Project, which needs edit access to it. Tasks
    the platform refuses (a slug the target already has, no access, another
    team) are listed with the reason, the rest are copied, and the command then
    exits 1.

    Examples:
        hud copy tb2 tb2-hard                         # every task
        hud copy tb2 tb2-hard -t fix-bug -t add-test  # only these tasks
        hud copy tb2 tb2-hard -t fix-bug -r <trace>   # a task and one rollout
        hud copy tb2 tb2-hard --job <job-id>          # tasks and a job's rollouts
        hud copy tb2 tb2-hard -r all --comments       # every rollout and comment
        hud copy tb2 tb2-hard --dry-run               # show the plan only
    """
    all_rollouts = _ALL in rollout_ids
    trace_ids = _ids("rollout", [ref for ref in rollout_ids if ref != _ALL])
    job_ids = _ids("job", jobs)
    if all_rollouts and (trace_ids or job_ids):
        raise CliError(
            "usage",
            "--rollout all already copies every rollout; drop the other --rollout and --job.",
            input={"rollout": rollout_ids, "job": jobs},
        )

    platform = PlatformClient.from_settings()
    origin = find_taskset(platform, source)
    if origin is None:
        raise CliError("not_found", f"Taskset not found: {source}", input={"source": source})
    tasks = _all_pages(platform, f"/tasksets/{origin.id}/tasks", Page[_TaskRow])
    if task_refs:
        tasks = [task for task in tasks if {task.id, task.external_id} & set(task_refs)]
        if missing := set(task_refs) - {
            ref for task in tasks for ref in (task.id, task.external_id)
        }:
            raise CliError(
                "not_found",
                f"Taskset {origin.name} has no task {', '.join(sorted(missing))}.",
                input={"task": sorted(missing)},
            )
    if not tasks:
        raise CliError(
            "not_found", f"Taskset {origin.name} has no tasks.", input={"source": source}
        )
    rollouts = _chosen_rollouts(platform, tasks, trace_ids, job_ids)

    existing = find_taskset(platform, target)
    placement: Placement | None = None
    if existing is None:
        if _is_id(target):
            raise CliError("not_found", f"Taskset not found: {target}", input={"target": target})
        placement = Placement.resolve(
            platform, DirectoryState(AuthScope.resolve(platform)).load(), flag=project
        )
        placement.require_writable()
        into = f"{target} (new, in {placement.label})"
    elif existing.id == origin.id:
        raise CliError(
            "usage", "The source and target are the same taskset.", input={"target": target}
        )
    elif project is not None:
        raise CliError(
            "usage",
            f"Taskset {existing.name} already exists; --project only places a new target.",
            input={"target": target, "project": project},
        )
    else:
        into = f"{existing.name} ({existing.id})"

    hud_console.key_value_table(
        {
            "From": origin.name,
            "Into": into,
            "Tasks": len(tasks),
            "Rollouts": _ALL if all_rollouts else len(rollouts),
            "Comments": "yes" if comments else "no",
            "Review state": "yes" if review_state else "no",
        }
    )
    plan = {
        "source": origin.name,
        "source_id": str(origin.id),
        "target": existing.name if existing else target,
        "target_id": str(existing.id) if existing else None,
        "create_target": existing is None,
        "task_count": len(tasks),
        "rollouts": _ALL if all_rollouts else list(rollouts),
    }
    if dry_run:
        hud_console.info("--dry-run: no changes made")
        return {**plan, "dry_run": True}
    CLI.confirm_or_abort("Copy as planned?", yes=yes, default=False)

    if placement is not None:
        destination = platform.post(
            "/tasksets", TasksetRecord, json={"name": target, "project_id": placement.project_id}
        )
    else:
        assert existing is not None
        destination = existing
    link = f"{settings.hud_web_url.rstrip('/')}/tasksets/{destination.id}"

    total = _CopyReply()
    for start in range(0, len(tasks), _COPY_BATCH):
        batch = [task.id for task in tasks[start : start + _COPY_BATCH]]
        payload: dict[str, Any] = {
            "task_ids": batch,
            "target_taskset_id": str(destination.id),
            "include_traces": all_rollouts,
            "include_comments": comments,
            "include_review_state": review_state,
            "on_slug_conflict": "suffix" if number_duplicates else "fail",
        }
        if picked := [trace for trace, task in rollouts.items() if task in batch]:
            payload["trace_ids"] = picked
        try:
            reply = make_request_sync(
                "POST",
                platform.url("/tasks/copy"),
                json=payload,
                api_key=platform.api_key,
                max_retries=0,
                reply=_CopyReply,
            )
        except (HudRequestError, HudNetworkError, HudTimeoutError) as exc:
            error = map_exception(exc, input={"target": str(destination.id)})
            error.suggestion = (
                f"{len(total.copied)} of {len(tasks)} tasks were copied before this request "
                f"failed. Open {link} to see what landed before copying the rest."
            )
            raise error from exc
        total = _CopyReply(
            copied=total.copied + reply.copied,
            failures=total.failures + reply.failures,
            environments=total.environments + reply.environments,
            traces_copied=total.traces_copied + reply.traces_copied,
            comments_copied=total.comments_copied + reply.comments_copied,
        )

    if total.failures:
        slugs = {task.id: task.external_id or task.name for task in tasks}
        table = Table(title="Not copied", title_justify="left")
        table.add_column("Task", style="cyan")
        table.add_column("ID", style="blue", no_wrap=True)
        table.add_column("Reason")
        for failure in total.failures:
            table.add_row(slugs.get(failure["task_id"], ""), failure["task_id"], failure["reason"])
        hud_console.stdout.print(table)
    (hud_console.success if total.copied else hud_console.error)(
        f"Copied into {destination.name}: tasks {len(total.copied)}/{len(tasks)}, "
        f"rollouts {total.traces_copied}, comments {total.comments_copied}, "
        f"environment copies {len(total.environments)}"
    )
    hud_console.info(f"  {link}")
    result = {
        **plan,
        "target": destination.name,
        "target_id": str(destination.id),
        "copied": total.copied,
        "failures": total.failures,
        "environments": total.environments,
        "rollouts_copied": total.traces_copied,
        "comments_copied": total.comments_copied,
    }
    return Result(result) if total.failures else result


def _chosen_rollouts(
    platform: PlatformClient, tasks: list[_TaskRow], trace_ids: list[str], jobs: list[str]
) -> dict[str, str]:
    """Trace id to task id for the rollouts --rollout and --job pick."""
    task_of_version: dict[str | None, str] = {
        task.latest_version_id: task.id for task in tasks if task.latest_version_id
    }
    chosen: dict[str, str] = {}
    for job_id in dict.fromkeys(jobs):
        try:
            traces = _all_pages(platform, f"/jobs/{job_id}/traces", Page[_TraceRow])
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Job", input={"job": job_id}) from exc
        found = {
            trace.id: task_of_version[trace.task_version_id]
            for trace in traces
            if trace.task_version_id in task_of_version
        }
        if not found:
            raise CliError(
                "not_found",
                f"Job {job_id} has no rollouts on the latest version of a task being copied.",
                input={"job": job_id},
            )
        chosen.update(found)
    for trace_id in dict.fromkeys(trace_ids):
        try:
            trace = platform.get(f"/trace/{trace_id}/info", _TraceRow)
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Rollout", input={"rollout": trace_id}) from exc
        if trace.task_version_id not in task_of_version:
            raise CliError(
                "conflict",
                f"Rollout {trace_id} did not run on the latest version of a task being copied.",
                suggestion="A copy takes each task's latest version, so only rollouts on that "
                "version come along. Drop the rollout, or add its task with --task.",
                input={"rollout": trace_id},
            )
        chosen[trace_id] = task_of_version[trace.task_version_id]
    return chosen


def _all_pages(platform: PlatformClient, path: str, reply: type[Page[_R]]) -> list[_R]:
    items: list[_R] = []
    while True:
        page = platform.get(path, reply, params={"limit": _PAGE_LIMIT, "offset": len(items)})
        items.extend(page.items)
        if not page.items or len(items) >= page.total:
            return items


def _ids(flag: str, refs: list[str]) -> list[str]:
    if malformed := [ref for ref in refs if not _is_id(ref)]:
        raise CliError(
            "usage",
            f"--{flag} takes an ID, not {', '.join(map(repr, malformed))}.",
            input={flag: malformed},
        )
    return [str(uuid.UUID(ref)) for ref in refs]


def _is_id(ref: str) -> bool:
    try:
        uuid.UUID(ref)
    except ValueError:
        return False
    return True
