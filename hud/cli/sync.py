from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from hud.cli import (
    CLI,
    CONFIG_PATH,
    AuthScope,
    CliError,
    DirectoryLink,
    DirectoryState,
    console,
)
from hud.cli.builds import RegistryEnvironment
from hud.cli.project import PROJECT_OPTION_HELP, Placement
from hud.cli.tasksets import (
    TasksetExport,
    download_taskset,
    find_taskset,
    plan_sync,
    upload_taskset,
)
from hud.environment.task import HudTask
from hud.eval.taskset import Taskset
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import PlatformClient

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

    [not dim]Uploads the new and changed tasks of a Python, JSON or JSONL file.

    Examples:
        hud sync tasks my-taskset              # the tasks of tasks.py
        hud sync tasks my-taskset rows.json    # the tasks of another file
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
    source: str = typer.Argument("tasks.py", help="Tasks file (.py, .json, .jsonl)"),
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
    console.header("Sync Tasks", icon="")

    if export:
        if link_target:
            raise ValueError("--link cannot be combined with --export")
        return _export(taskset, Path(export))

    console.progress_message(f"Collecting tasks from {source}...")
    local_taskset = Taskset.from_file(source, HudTask)
    if not local_taskset:
        raise ValueError(f"No Task objects found in: {source}")
    console.success(f"Found {len(local_taskset)} task(s)")
    if task_filter:
        local_taskset = local_taskset.filter([task_filter])
        if not local_taskset:
            raise ValueError(f"No task found with slug '{task_filter}'")

    return _sync(
        local_taskset,
        taskset,
        project=project,
        link_target=link_target,
        yes=yes,
        dry_run=dry_run,
        force=force,
    )


def _target_ref(taskset: str | None, link: DirectoryLink) -> str:
    if taskset:
        return taskset
    if link.taskset_id is None:
        raise ValueError(
            "No taskset specified. Pass a taskset name/ID or run "
            "'hud sync tasks <name>' first to store it."
        )
    console.info(f"Using taskset ID from {CONFIG_PATH}")
    return str(link.taskset_id)


async def _export(taskset: str | None, out: Path) -> dict[str, Any]:
    async with PlatformClient() as platform:
        state = DirectoryState(await AuthScope.resolve(platform))
        link = state.load()
        target_ref = _target_ref(taskset, link)
        console.progress_message("Fetching remote taskset...")
        remote = await download_taskset(platform, target_ref)
        if not remote:
            console.warning("No tasks found in taskset")
        if out.suffix.lower() == ".csv":
            _write_csv(remote, out)
        else:
            remote.to_file(out)
        console.success(f"Exported {len(remote)} tasks to {out}")
        return {
            "action": "export",
            "taskset": target_ref,
            "path": str(out),
            "task_count": len(remote),
        }


async def _sync(
    local_taskset: Taskset[HudTask],
    taskset: str | None,
    *,
    project: str | None,
    link_target: bool,
    yes: bool,
    dry_run: bool,
    force: bool,
) -> dict[str, Any]:
    async with PlatformClient() as platform:
        state = DirectoryState(await AuthScope.resolve(platform))
        link = state.load()
        target_ref = _target_ref(taskset, link)

        if link.registry_id is not None:
            try:
                linked = await platform.get(f"/registry/{link.registry_id}", RegistryEnvironment)
            except HudRequestError as exc:
                if exc.status_code != 404:
                    raise
                raise CliError(
                    "not_found",
                    f"Environment {link.registry_id} is inaccessible or deleted.",
                    suggestion="Run 'hud deploy' to link this directory to the environment it "
                    "deploys.",
                ) from exc
            linked_name = linked.name
            named = {row.env for task in local_taskset for row in (task, task.verifier) if row}
            mismatched = named - {linked_name}
            if mismatched:
                console.warning(
                    "Local task env names do not match the linked platform environment "
                    f"'{linked_name}': {', '.join(sorted(mismatched))}"
                )

        placement = await Placement.resolve(platform, link, flag=project)

        record = await find_taskset(platform, target_ref)
        name = target_ref if record is None else record.name
        if record is None:
            console.info(f"Taskset '{name}' not found; it will be created")
            rows = []
        elif force:
            rows = []
        else:
            remote = await platform.get(f"/tasksets/{record.id}/export", TasksetExport)
            rows = remote.tasks
        plan = plan_sync(local_taskset, rows)

        plan_payload = {
            "taskset": name,
            "create_count": len(plan.to_create),
            "update_count": len(plan.to_update),
            "unchanged_count": len(plan.unchanged),
            "remote_only_count": len(plan.remote_only),
            "to_apply": [task.id for task in plan.to_apply],
        }
        if force:
            console.info(f"\n  --force: uploading all {len(plan.to_apply)} task(s)")
        else:
            console.info(f"\nSync plan for '{name}'")
            console.info(f"  Create: {len(plan.to_create)}")
            console.info(f"  Update: {len(plan.to_update)}")
            console.info(f"  Unchanged: {len(plan.unchanged)}")
            console.info(f"  Remote-only: {len(plan.remote_only)}")

        if not plan.to_apply:
            if link_target and not dry_run:
                if record is None:
                    raise CliError("not_found", "Cannot link a taskset that does not exist")
                state.update(DirectoryLink(taskset_id=record.id))
            console.success("All tasks up to date")
            return {**plan_payload, "status": "up_to_date", "dry_run": dry_run}
        if dry_run:
            console.info("\n  --dry-run: no changes made")
            return {**plan_payload, "dry_run": True, "action": "sync_tasks"}

        console.confirm_or_abort("Proceed?", yes=yes, default=False)
        placement.require_writable()

        console.progress_message("Uploading tasks...")
        try:
            result = await upload_taskset(
                platform,
                name,
                plan.to_apply,
                project_id=placement.project_id,
                taskset_id=record.id if record else None,
            )
        except HudRequestError as exc:
            raise CliError.from_http(exc, input={"taskset": name}) from exc

        if link_target or (link.taskset_id is None and project is None):
            if state.update(DirectoryLink(taskset_id=result["taskset_id"])):
                console.dim_info("Taskset ID saved to:", str(CONFIG_PATH))
            console.info(f"  {platform.settings.web_url}/tasksets/{result['taskset_id']}")

        console.success("Sync complete")
        console.info(f"  + {result['tasks_created']} created, ~ {result['tasks_updated']} updated")
        return {
            **plan_payload,
            "status": "synced",
            "tasks_created": result["tasks_created"],
            "tasks_updated": result["tasks_updated"],
            "taskset_id": str(result["taskset_id"]),
        }


def _write_csv(rows: Taskset[HudTask], path: Path) -> None:
    arg_keys = sorted({key for row in rows for key in row.args})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slug", "id", "env", *(f"arg:{key}" for key in arg_keys)])
        for row in rows:
            args = [row.args.get(key) for key in arg_keys]
            cells = [json.dumps(arg) if isinstance(arg, dict | list) else arg for arg in args]
            writer.writerow([row.slug, row.id, row.env, *cells])
