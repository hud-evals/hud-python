"""``hud copy``: copy a taskset's tasks, and chosen rollouts, into another taskset."""

from __future__ import annotations

import uuid
from typing import Any, TypeVar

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
_ENDED_TRACE_STATUSES = frozenset({"completed", "error", "cancelled"})
_PROBLEMS_SHOWN = 5
_ALL = "all"


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


_R = TypeVar("_R", bound=_Record)


class _TaskRow(_Record):
    id: str
    name: str
    external_id: str | None = None
    latest_version_id: str | None = None

    @property
    def slug(self) -> str:
        return self.external_id or self.name


class _TraceInfo(_Record):
    id: str
    status: str
    task_id: str | None = None
    task_version_id: str | None = None


class _JobRecord(_Record):
    id: str
    name: str | None = None


class _JobTrace(_Record):
    id: str
    status: str
    task_version_id: str | None = None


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
        [],
        "--job",
        "-j",
        help="Job ID whose rollouts of the copied tasks to copy (repeatable)",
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
    trace_refs = [ref for ref in rollout_ids if ref != _ALL]
    if all_rollouts and (trace_refs or jobs):
        raise CliError(
            "usage",
            "--rollout all already copies every rollout; drop the other --rollout and --job.",
            input={"rollout": rollout_ids, "job": jobs},
        )
    _require_ids("--rollout", trace_refs, "a rollout (trace) ID or 'all'")
    _require_ids("--job", jobs, "a job ID")
    platform = PlatformClient.from_settings()
    origin = find_taskset(platform, source)
    if origin is None:
        raise CliError("not_found", f"Taskset not found: {source}", input={"source": source})
    every_task = _all_pages(platform, f"/tasksets/{origin.id}/tasks", Page[_TaskRow])
    tasks = _selected_tasks(origin, every_task, task_refs)
    rollouts = _chosen_rollouts(platform, origin, every_task, tasks, trace_refs, jobs)
    existing, placement = _target(platform, target, project=project, origin=origin)

    if existing is not None:
        into = f"{existing.name} ({existing.id})"
    else:
        assert placement is not None
        into = f"{target} (new, in {placement.label})"
    rollout_plan = "all" if all_rollouts else (str(len(rollouts)) if rollouts else "none")
    also = [label for on, label in ((comments, "comments"), (review_state, "review state")) if on]
    hud_console.key_value_table(
        {
            "From": origin.name,
            "Into": into,
            "Tasks": str(len(tasks)),
            "Rollouts": rollout_plan,
            "Also": ", ".join(also) or "nothing else",
        }
    )
    plan = {
        "source": origin.name,
        "source_id": str(origin.id),
        "target": existing.name if existing else target,
        "target_id": str(existing.id) if existing else None,
        "create_target": existing is None,
        "task_count": len(tasks),
        "rollouts": "all" if all_rollouts else list(rollouts),
    }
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
        batch_ids = {task.id for task in batch}
        payload: dict[str, Any] = {
            "task_ids": [task.id for task in batch],
            "target_taskset_id": str(destination.id),
            "include_traces": all_rollouts,
            "include_comments": comments,
            "include_review_state": review_state,
            "on_slug_conflict": "suffix" if number_duplicates else "fail",
        }
        trace_ids = [trace for trace, task_id in rollouts.items() if task_id in batch_ids]
        if trace_ids:
            payload["trace_ids"] = trace_ids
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

    slugs = {task.id: task.slug for task in tasks}
    _print_failures(reply.failures, slugs)
    extras = [
        _count(count, noun)
        for count, noun in (
            (reply.traces_copied, "rollout"),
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
        "copied": [
            {
                "source_task_id": item.source_task_id,
                "task_id": item.task_id,
                "slug": item.external_id,
            }
            for item in reply.copied
        ],
        "failures": [
            {
                "task_id": item.task_id,
                "slug": item.external_id or slugs.get(item.task_id),
                "code": item.code,
                "reason": item.reason,
            }
            for item in reply.failures
        ],
        "environments": [
            {"source_environment_id": item.source_registry_id, "environment_id": item.registry_id}
            for item in reply.environments
        ],
        "rollouts_copied": reply.traces_copied,
        "comments_copied": reply.comments_copied,
    }
    return Result(result) if reply.failures else result


def _require_ids(flag: str, refs: list[str], expected: str) -> None:
    malformed = []
    for ref in refs:
        try:
            uuid.UUID(ref)
        except ValueError:
            malformed.append(ref)
    if malformed:
        raise CliError(
            "usage",
            f"{flag} takes {expected}, not {', '.join(map(repr, malformed))}.",
            input={flag.removeprefix("--"): malformed},
        )


def _all_pages(platform: PlatformClient, path: str, reply: type[Page[_R]]) -> list[_R]:
    items: list[_R] = []
    while True:
        page = platform.get(path, reply, params={"limit": _PAGE_LIMIT, "offset": len(items)})
        items.extend(page.items)
        if not page.items or len(items) >= page.total:
            return items


def _selected_tasks(
    origin: TasksetRecord, every_task: list[_TaskRow], task_refs: list[str]
) -> list[_TaskRow]:
    tasks = every_task
    if task_refs:
        wanted = set(task_refs)
        tasks = [task for task in every_task if wanted & {task.id, task.external_id}]
        found = {ref for task in tasks for ref in (task.id, task.external_id)}
        missing = [ref for ref in dict.fromkeys(task_refs) if ref not in found]
        if missing:
            raise CliError(
                "not_found",
                f"Taskset {origin.name!r} has no task {', '.join(map(repr, missing))}.",
                input={"source": str(origin.id), "task": missing},
            )
    if not tasks:
        raise CliError(
            "not_found", f"Taskset {origin.name!r} has no tasks.", input={"source": str(origin.id)}
        )
    return tasks


def _chosen_rollouts(
    platform: PlatformClient,
    origin: TasksetRecord,
    every_task: list[_TaskRow],
    tasks: list[_TaskRow],
    rollout_ids: list[str],
    jobs: list[str],
) -> dict[str, str]:
    """The rollouts ``--rollout`` and ``--job`` pick, as trace id to task id.

    A rollout can come along only when it has ended and ran on the latest version
    of a task being copied; any other picked rollout refuses the whole copy.
    """
    in_source = {task.id: task for task in every_task}
    selected = {task.id for task in tasks}
    latest = {task.latest_version_id: task for task in tasks if task.latest_version_id}
    older_version_task: dict[str, str] = {}
    chosen: dict[str, str] = {}
    problems: list[str] = []

    for trace_id in dict.fromkeys(rollout_ids):
        info = _trace_info(platform, trace_id)
        task = in_source.get(info.task_id or "")
        if task is None:
            problems.append(f"{info.id} is not a rollout of a task in {origin.name}")
        elif task.id not in selected:
            problems.append(f"{info.id} is a rollout of {task.slug}, which is not being copied")
        elif info.task_version_id != task.latest_version_id:
            problems.append(f"{info.id} ran on an older version of {task.slug}")
        elif info.status not in _ENDED_TRACE_STATUSES:
            problems.append(f"{info.id} has not ended")
        else:
            chosen[info.id] = task.id

    for job_id in dict.fromkeys(jobs):
        try:
            job = platform.get(f"/jobs/{uuid.UUID(job_id)}", _JobRecord)
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Job", input={"job": job_id}) from exc
        found = 0
        for trace in _all_pages(platform, f"/jobs/{job.id}/traces", Page[_JobTrace]):
            if trace.task_version_id is None:
                continue
            task = latest.get(trace.task_version_id)
            if task is None:
                if trace.task_version_id not in older_version_task:
                    info = _trace_info(platform, trace.id)
                    older_version_task[trace.task_version_id] = info.task_id or ""
                older_task_id = older_version_task[trace.task_version_id]
                if older_task_id in selected:
                    found += 1
                    problems.append(
                        f"{trace.id} (job {job.name or job.id}) ran on an older version of "
                        f"{in_source[older_task_id].slug}"
                    )
                continue
            found += 1
            if trace.status not in _ENDED_TRACE_STATUSES:
                problems.append(f"{trace.id} (job {job.name or job.id}) has not ended")
            else:
                chosen.setdefault(trace.id, task.id)
        if not found:
            raise CliError(
                "not_found",
                f"Job {job.name or job.id} has no rollouts of the tasks being copied.",
                input={"job": job_id},
            )

    if problems:
        shown = "; ".join(problems[:_PROBLEMS_SHOWN])
        more = len(problems) - _PROBLEMS_SHOWN
        raise CliError(
            "conflict",
            f"{_count(len(problems), 'chosen rollout')} cannot be copied: {shown}"
            + (f"; and {more} more" if more > 0 else "")
            + ".",
            suggestion="A copy takes each task's latest version, so only ended rollouts on "
            "that version come along. Drop the others, or add their tasks with --task.",
            input={"rollout": rollout_ids, "job": jobs},
        )
    return chosen


def _trace_info(platform: PlatformClient, trace_id: str) -> _TraceInfo:
    try:
        return platform.get(f"/trace/{uuid.UUID(trace_id)}/info", _TraceInfo)
    except HudRequestError as exc:
        raise CliError.from_http(exc, resource="Rollout", input={"rollout": trace_id}) from exc


def _target(
    platform: PlatformClient, target: str, *, project: str | None, origin: TasksetRecord
) -> tuple[TasksetRecord | None, Placement | None]:
    """The existing taskset ``target`` names, or the Project a new one would go to."""
    record = find_taskset(platform, target)
    if record is None:
        try:
            uuid.UUID(target)
        except ValueError:
            link = DirectoryState(AuthScope.resolve(platform)).load()
            placement = Placement.resolve(platform, link, flag=project)
            placement.require_writable()
            return None, placement
        raise CliError("not_found", f"Taskset not found: {target}", input={"target": target})
    if record.id == origin.id:
        raise CliError(
            "usage", "The source and target are the same taskset.", input={"target": target}
        )
    if not record.can_edit:
        raise CliError(
            "permission_denied",
            f"You cannot edit taskset {record.name!r}, so nothing can be copied into it.",
            input={"target": target},
        )
    if project is not None:
        raise CliError(
            "usage",
            f"Taskset {record.name!r} already exists; "
            "--project only places a target this command creates.",
            input={"target": target, "project": project},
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
    input = {"target": str(destination.id)}
    error = (
        CliError.from_http(exc, input=input)
        if isinstance(exc, HudRequestError)
        else CliError("failure", str(exc), input=input)
    )
    error.suggestion = f"Open {link} to see which tasks were copied before copying the rest."
    return error


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _print_failures(failures: list[_Failure], slugs: dict[str, str]) -> None:
    if not failures:
        return
    table = Table(title="Not copied", title_justify="left")
    table.add_column("Task", style="cyan")
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Reason")
    for failure in failures:
        slug = failure.external_id or slugs.get(failure.task_id, "")
        table.add_row(slug, failure.task_id, failure.reason)
    hud_console.stdout.print(table)
