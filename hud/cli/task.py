from __future__ import annotations

import uuid
from typing import Annotated, Any, cast

import typer
from pydantic import ConfigDict, with_config
from rich.table import Table
from typing_extensions import TypedDict

from hud.cli import CLI, AuthScope, CliError, DirectoryState, Result, console, map_exception
from hud.cli.project import PROJECT_OPTION_HELP, Placement, Project
from hud.cli.tasksets import TasksetRecord, find_taskset, get_taskset
from hud.utils.exceptions import HudNetworkError, HudRequestError, HudTimeoutError
from hud.utils.platform import Page, PlatformClient

_PAGE_LIMIT = 1000
_COPY_BATCH = 500
_ALL = "all"


@with_config(ConfigDict(extra="allow"))
class _TaskRow(TypedDict):
    id: str
    name: str
    external_id: str | None
    latest_version_id: str | None


@with_config(ConfigDict(extra="allow"))
class _TraceRow(TypedDict):
    id: str
    task_version_id: str | None


@with_config(ConfigDict(extra="allow"))
class _Failure(TypedDict):
    task_id: str
    reason: str


@with_config(ConfigDict(extra="allow"))
class _CopyReply(TypedDict):
    copied: list[dict[str, Any]]
    failures: list[_Failure]
    environments: list[dict[str, Any]]
    traces_copied: int
    comments_copied: int


task_app = CLI(
    name="task",
    help="Work with the tasks of platform tasksets.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@task_app.command(
    "copy",
    help="""Copy tasks, and chosen rollouts, from one platform taskset into another.

    Each task is copied at its latest version, so only rollouts on that version
    can come along: --rollout picks them one by one, --job picks a job's
    rollouts of the copied tasks, and --rollout all takes all of them. A task on
    an environment private to another Project brings its own copy of that
    environment into the target's Project, which needs edit access to it. Tasks
    the platform refuses (a slug the target already has, no access, another
    team) are listed with the reason, the rest are copied, and the command then
    exits 1.

    [not dim]Examples:
        hud task copy tb2 tb2-hard                        # every task
        hud task copy tb2 tb2-hard -t fix-bug -t add-test # only these tasks
        hud task copy tb2 tb2-hard -t fix-bug -r <trace>  # a task and a rollout
        hud task copy tb2 tb2-hard --job <job-id>         # and a job's rollouts
        hud task copy tb2 tb2-hard -r all --comments      # all rollouts, comments
        hud task copy tb2 tb2-hard --dry-run              # show the plan only[/not dim]""",
)
async def copy_command(
    source: str = typer.Argument(help="Taskset name or ID to copy from"),
    target: str = typer.Argument(
        help="Taskset name or ID to copy into; a name no taskset has creates one"
    ),
    *,
    task_refs: list[str] | None = typer.Option(
        None, "--task", "-t", help="Slug or ID of a task to copy (repeatable); default: every task"
    ),
    rollout_ids: list[str] | None = typer.Option(
        None,
        "--rollout",
        "-r",
        help="Rollout (trace) ID to copy along with its task (repeatable), "
        "or 'all' for every rollout of each copied task",
    ),
    jobs: list[str] | None = typer.Option(
        None, "--job", "-j", help="Job ID whose rollouts of the copied tasks to copy (repeatable)"
    ),
    comments: Annotated[bool, typer.Option("--comments", help="Copy each task's comments")] = False,
    review_state: Annotated[
        bool,
        typer.Option(
            "--review-state", help="Keep each task's review state, recorded as your decision"
        ),
    ] = False,
    number_duplicates: Annotated[
        bool,
        typer.Option(
            "--number-duplicates",
            help="Copy a task whose slug the target already has under a numbered slug, not skip it",
        ),
    ] = False,
    project: Annotated[
        str | None,
        typer.Option("--project", help=f"For a target this command creates: {PROJECT_OPTION_HELP}"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompts (required in non-interactive terminals).",
        ),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the planned action without making changes.")
    ] = False,
) -> Any:
    rollout_ids = rollout_ids or []
    all_rollouts = _ALL in rollout_ids
    trace_ids = _ids("rollout", [ref for ref in rollout_ids if ref != _ALL])
    job_ids = _ids("job", jobs or [])
    if all_rollouts and (trace_ids or job_ids):
        raise CliError(
            "usage",
            "--rollout all already copies every rollout; drop the other --rollout and --job.",
            input={"rollout": rollout_ids, "job": jobs},
        )

    async with PlatformClient() as platform:
        origin = await get_taskset(platform, source)
        tasks = await platform.get_all(
            f"/tasksets/{origin.id}/tasks", Page[_TaskRow], limit=_PAGE_LIMIT
        )
        if task_refs:
            by_ref = {
                ref: task for task in tasks for ref in (task["id"], task["external_id"]) if ref
            }
            chosen = {ref: by_ref.get(ref) or by_ref.get(_canonical(ref)) for ref in task_refs}
            if missing := sorted(ref for ref, task in chosen.items() if task is None):
                raise CliError(
                    "not_found",
                    f"Taskset {origin.name} has no task {', '.join(missing)}.",
                    input={"task": missing},
                )
            picked = {task["id"] for task in chosen.values() if task}
            tasks = [task for task in tasks if task["id"] in picked]
        if not tasks:
            raise CliError(
                "not_found", f"Taskset {origin.name} has no tasks.", input={"source": source}
            )
        rollouts = await _chosen_rollouts(platform, tasks, trace_ids, job_ids)

        existing = await find_taskset(platform, target)
        placement: Placement | None = None
        if existing is None:
            link = DirectoryState(await AuthScope.resolve(platform)).load()
            placement = await Placement.resolve(platform, link, flag=project)
            placement.require_writable()
            into = f"{target} (new, in {placement.label})"
        else:
            await _require_target(platform, existing, origin=origin, target=target, project=project)
            into = f"{existing.name} ({existing.id})"

        console.stderr.print(
            console.key_value_table(
                {
                    "From": origin.name,
                    "Into": into,
                    "Tasks": str(len(tasks)),
                    "Rollouts": _ALL if all_rollouts else str(len(rollouts)),
                    "Comments": "yes" if comments else "no",
                    "Review state": "yes" if review_state else "no",
                }
            )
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
            console.info("\n  --dry-run: no changes made")
            return {**plan, "dry_run": True}
        console.confirm_or_abort("Copy as planned?", yes=yes, default=False)

        destination = existing or await platform.post(
            "/tasksets",
            TasksetRecord,
            json={"name": target, "project_id": cast("Placement", placement).project_id},
        )
        link = f"{platform.settings.web_url}/tasksets/{destination.id}"

        copied: list[dict[str, Any]] = []
        failures: list[_Failure] = []
        environments: list[dict[str, Any]] = []
        rollouts_copied = comments_copied = 0
        for start in range(0, len(tasks), _COPY_BATCH):
            batch = [task["id"] for task in tasks[start : start + _COPY_BATCH]]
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
                reply = await platform.post("/tasks/copy", _CopyReply, json=payload, retry=False)
            except (HudRequestError, HudNetworkError, HudTimeoutError) as exc:
                error = map_exception(exc, input={"target": str(destination.id)})
                error.suggestion = (
                    f"{len(copied)} of {len(tasks)} tasks were copied before this request failed. "
                    f"Open {link} to see what landed before copying the rest."
                )
                raise error from exc
            copied += reply["copied"]
            failures += reply["failures"]
            environments += reply["environments"]
            rollouts_copied += reply["traces_copied"]
            comments_copied += reply["comments_copied"]

        if failures:
            slugs = {task["id"]: task["external_id"] or task["name"] for task in tasks}
            table = Table(title="Not copied", title_justify="left")
            table.add_column("Task", style="cyan")
            table.add_column("ID", style="blue", no_wrap=True)
            table.add_column("Reason")
            for failure in failures:
                table.add_row(
                    slugs.get(failure["task_id"], ""), failure["task_id"], failure["reason"]
                )
            console.stdout.print(table)
        (console.success if copied else console.error)(
            f"Copied into {destination.name}: tasks {len(copied)}/{len(tasks)}, "
            f"rollouts {rollouts_copied}, comments {comments_copied}, "
            f"environment copies {len(environments)}"
        )
        console.info(f"  {link}")
        result = {
            **plan,
            "target": destination.name,
            "target_id": str(destination.id),
            "copied": copied,
            "failures": failures,
            "environments": environments,
            "rollouts_copied": rollouts_copied,
            "comments_copied": comments_copied,
        }
        return Result(result) if failures else result


async def _require_target(
    platform: PlatformClient,
    record: TasksetRecord,
    *,
    origin: TasksetRecord,
    target: str,
    project: str | None,
) -> None:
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
    if project is not None and (await Project.resolve(platform, project)).id != str(
        record.project_id
    ):
        raise CliError(
            "usage",
            f"Taskset {record.name!r} is in another Project; --project only places a "
            "taskset this command creates.",
            input={"target": target, "project": project},
        )


async def _chosen_rollouts(
    platform: PlatformClient, tasks: list[_TaskRow], trace_ids: list[str], job_ids: list[str]
) -> dict[str, str]:
    task_of_version: dict[str | None, str] = {
        task["latest_version_id"]: task["id"] for task in tasks if task["latest_version_id"]
    }
    chosen: dict[str, str] = {}
    for job_id in dict.fromkeys(job_ids):
        try:
            traces = await platform.get_all(
                f"/jobs/{job_id}/traces", Page[_TraceRow], limit=_PAGE_LIMIT
            )
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Job", input={"job": job_id}) from exc
        found = {
            trace["id"]: task_of_version[version]
            for trace in traces
            if (version := trace["task_version_id"]) in task_of_version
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
            trace = await platform.get(f"/trace/{trace_id}/info", _TraceRow)
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Rollout", input={"rollout": trace_id}) from exc
        version = trace["task_version_id"]
        if version not in task_of_version:
            raise CliError(
                "conflict",
                f"Rollout {trace_id} did not run on the latest version of a task being copied.",
                suggestion="A copy takes each task's latest version, so only rollouts on that "
                "version come along. Drop the rollout, or add its task with --task.",
                input={"rollout": trace_id},
            )
        chosen[trace_id] = task_of_version[version]
    return chosen


def _canonical(ref: str) -> str:
    try:
        return str(uuid.UUID(ref))
    except ValueError:
        return ref


def _ids(flag: str, refs: list[str]) -> list[str]:
    ids: list[str] = []
    for ref in refs:
        try:
            ids.append(str(uuid.UUID(ref)))
        except ValueError:
            raise CliError(
                "usage", f"--{flag} takes an ID, not {ref!r}.", input={flag: ref}
            ) from None
    return ids
