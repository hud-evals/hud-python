from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from uuid import UUID

import typer

from hud.cli import (
    CLI,
    CONFIG_PATH,
    AuthScope,
    CliError,
    DirectoryLink,
    DirectoryState,
)
from hud.cli.deploy import RegistryEnvironment
from hud.cli.hud_console import HUDConsole
from hud.cli.project import PROJECT_OPTION_HELP, Placement
from hud.cli.tasksets import TasksetExport, diff, download_taskset, find_taskset, upload_taskset
from hud.environment.task import hud_rows
from hud.eval.taskset import Taskset
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from hud.environment.task import HudTask

sync_app = CLI(
    name="sync",
    help="Sync tasks to a platform taskset",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@sync_app.command(
    "tasks",
    help="""Sync local task definitions to a platform taskset.

    [not dim]Collects Task objects from Python files, directories, or JSON,
    diffs against the remote taskset, and uploads changes.

    Examples:
        hud sync tasks my-taskset              # scan cwd, sync to 'my-taskset'
        hud sync tasks my-taskset tasks.py     # from specific file
        hud sync tasks my-taskset tasks/       # from directory
        hud sync tasks                         # use stored taskset ID from .hud/config.json
        hud sync tasks my-taskset --dry-run    # preview without uploading
        hud sync tasks my-taskset --yes        # skip confirmation (CI)
        hud sync tasks my-taskset --export tasks.csv   # export to CSV
        hud sync tasks my-taskset --export tasks.json  # export to JSON
        hud sync tasks my-taskset --dry-run --json     # machine-readable plan[/not dim]""",
)
def sync_tasks_command(
    taskset: str | None = typer.Argument(
        None,
        help="Taskset name or ID (reads from .hud/config.json if omitted)",
    ),
    source: str = typer.Argument(
        ".",
        help="Source: Python file, directory, or JSON/JSONL (default: current directory)",
    ),
    *,
    link_target: Annotated[
        bool,
        typer.Option(
            "--link",
            help="Save this taskset as the directory's default after syncing",
        ),
    ] = False,
    project: str | None = typer.Option(
        None,
        "--project",
        help=PROJECT_OPTION_HELP,
    ),
    task_filter: str | None = typer.Option(
        None,
        "--task",
        help="Only sync tasks matching this slug",
    ),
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
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Upload every task, including those whose content matches the remote taskset",
        ),
    ] = False,
    export: str | None = typer.Option(
        None,
        "--export",
        help="Export remote tasks to a file instead of syncing. Supports .json, .jsonl, and .csv",
    ),
) -> Any:
    hud_console = HUDConsole()
    hud_console.header("Sync Tasks", icon="")

    platform = PlatformClient.from_settings()
    state = DirectoryState(AuthScope.resolve(platform))
    link = state.load()

    target_ref = taskset or (str(link.taskset_id) if link.taskset_id else None)
    if not target_ref:
        raise ValueError(
            "No taskset specified. Pass a taskset name/ID or run "
            "'hud sync tasks <name>' first to store it."
        )
    if taskset is None:
        hud_console.info(f"Using taskset ID from {CONFIG_PATH}")

    if export:
        if link_target:
            raise ValueError("--link cannot be combined with --export")
        hud_console.progress_message("Fetching remote taskset...")
        remote = download_taskset(platform, target_ref)
        if not remote:
            hud_console.warning("No tasks found in taskset")
        out = Path(export)
        if out.suffix.lower() == ".csv":
            _write_csv(hud_rows(remote), out)
        else:
            remote.to_file(out)
        hud_console.success(f"Exported {len(remote)} tasks to {out}")
        return {
            "action": "export",
            "taskset": target_ref,
            "path": str(out),
            "task_count": len(remote),
        }

    hud_console.progress_message(f"Collecting tasks from {source}...")
    local_taskset = Taskset.from_file(source)
    if not local_taskset:
        raise ValueError(f"No Task objects found in: {source}")
    hud_console.success(f"Found {len(local_taskset)} task(s)")
    if task_filter:
        local_taskset = local_taskset.filter([task_filter])
        if not local_taskset:
            raise ValueError(f"No task found with slug '{task_filter}'")
    local_rows = hud_rows(local_taskset)

    if link.registry_id is not None:
        try:
            linked_name = platform.get(f"/registry/{link.registry_id}", RegistryEnvironment).name
        except HudRequestError as exc:
            if exc.status_code != 404:
                raise
            raise CliError(
                "not_found",
                f"Environment {link.registry_id} is inaccessible or deleted.",
                suggestion="Run 'hud deploy' to link this directory to the environment it deploys.",
            ) from exc
        named = {row.env for task in local_rows for row in (task, task.verifier) if row}
        mismatched = named - {linked_name}
        if mismatched:
            hud_console.warning(
                "Local task env names do not match the linked platform environment "
                f"'{linked_name}': {', '.join(sorted(mismatched))}"
            )

    placement = Placement.resolve(platform, link, flag=project)

    record = find_taskset(platform, target_ref)
    if record is not None:
        remote = (
            TasksetExport(name=record.name, tasks=[])
            if force
            else platform.get(f"/tasksets/{record.id}/export", TasksetExport)
        )
    elif not _is_id(target_ref):
        hud_console.info(f"Taskset '{target_ref}' not found; it will be created")
        remote = TasksetExport(name=target_ref, tasks=[])
    else:
        raise CliError(
            error="not_found",
            message=f"Taskset not found: {target_ref}",
            input={"taskset": target_ref},
            suggestion="Pass a taskset name to create it, or use an existing id.",
        )
    plan = diff(local_rows, remote)

    plan_payload = {
        "taskset": plan.taskset_name,
        "create_count": len(plan.to_create),
        "update_count": len(plan.to_update),
        "unchanged_count": len(plan.unchanged),
        "remote_only_count": len(plan.remote_only),
        "to_apply": [task.id for task in plan.to_apply],
    }
    if force:
        hud_console.info(f"\n  --force: uploading all {len(plan.to_apply)} task(s)")
    else:
        hud_console.info(f"\nSync plan for '{plan.taskset_name}'")
        hud_console.info(f"  Create: {len(plan.to_create)}")
        hud_console.info(f"  Update: {len(plan.to_update)}")
        hud_console.info(f"  Unchanged: {len(plan.unchanged)}")
        hud_console.info(f"  Remote-only: {len(plan.remote_only)}")

    if not plan.to_apply:
        if link_target and not dry_run:
            if record is None:
                raise CliError("not_found", "Cannot link a taskset that does not exist")
            state.update(DirectoryLink(taskset_id=record.id))
        hud_console.success("All tasks up to date")
        return {**plan_payload, "status": "up_to_date", "dry_run": dry_run}
    if dry_run:
        hud_console.info("\n  --dry-run: no changes made")
        return {**plan_payload, "dry_run": True, "action": "sync_tasks"}

    CLI.confirm_or_abort("Proceed?", yes=yes, default=False)
    placement.require_writable()

    hud_console.progress_message("Uploading tasks...")
    try:
        result = upload_taskset(
            platform,
            plan.taskset_name,
            plan.to_apply,
            project_id=placement.project_id,
            taskset_id=None if record is None else str(record.id),
        )
    except HudRequestError as exc:
        raise CliError.from_http(exc, input={"taskset": plan.taskset_name}) from exc

    if link_target or (link.taskset_id is None and project is None):
        if state.update(DirectoryLink(taskset_id=UUID(result["taskset_id"]))):
            hud_console.dim_info("Taskset ID saved to:", str(CONFIG_PATH))
        hud_console.info(f"  {platform.web_url}/tasksets/{result['taskset_id']}")

    hud_console.success("Sync complete")
    hud_console.info(f"  + {result['tasks_created']} created, ~ {result['tasks_updated']} updated")
    return {
        **plan_payload,
        "status": "synced",
        "tasks_created": result["tasks_created"],
        "tasks_updated": result["tasks_updated"],
        "taskset_id": result["taskset_id"],
    }


def _write_csv(rows: list[HudTask], path: Path) -> None:
    arg_keys = sorted({key for row in rows for key in row.args})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slug", "id", "env", *(f"arg:{key}" for key in arg_keys)])
        for row in rows:
            args = [row.args.get(key) for key in arg_keys]
            cells = [json.dumps(arg) if isinstance(arg, dict | list) else arg for arg in args]
            writer.writerow([row.slug, row.id, row.env, *cells])


def _is_id(ref: str) -> bool:
    try:
        UUID(ref)
    except ValueError:
        return False
    return True
