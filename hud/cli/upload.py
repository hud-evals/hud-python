from __future__ import annotations

import asyncio
import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.table import Table
from rich.text import Text

from hud.cli import AuthScope, CliError, DirectoryLink, DirectoryState, Result, console
from hud.cli.project import Placement, Project
from hud.cli.tasksets import TasksetRecord, find_taskset
from hud.integrations.harbor.importing import ImportReport, TaskStatus, import_bundle
from hud.utils.naming import normalize_environment_name
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from rich.console import Console

    from hud.integrations.harbor.bundle import Bundle, Problem

UPLOAD_HELP = """Upload Harbor tasks and job runs into a taskset.

Reads Harbor task, dataset, and job folders, or one .zip of them, and checks them on
this machine before anything is sent. Each task folder becomes an environment and a
task of the taskset; each job folder becomes a HUD job whose trials are traces of the
tasks they ran. Runs of tasks imported earlier link to them, so a job can be imported
on its own. Uploading the same folders again resumes an upload that stopped.

[not dim]Examples:
    hud upload ./tasks ./jobs/2026-10-01__12-00 --taskset tb2
    hud upload ./jobs/2026-10-02__09-00          # into the directory's taskset
    hud upload bundle.zip -t tb2 --yes --json
    hud upload ./tasks --dry-run[/not dim]"""

_STATUS_STYLE: dict[TaskStatus, str] = {
    "imported": "green",
    "updated": "cyan",
    "unchanged": "dim",
    "skipped": "yellow",
    "failed": "red",
}


@dataclass(frozen=True)
class _Target:
    name: str
    destination: str | Placement


async def upload_command(
    paths: list[Path] = typer.Argument(
        ...,
        help="Harbor task, dataset, or job folders, or one .zip of them",
    ),
    taskset: str | None = typer.Option(
        None,
        "--taskset",
        "-t",
        help=(
            "Taskset name or ID to upload into; a new name creates it. Defaults to the "
            "directory's taskset, then a taskset named after the first folder."
        ),
    ),
    project: str | None = typer.Option(
        None,
        "--project",
        help=(
            "Project name or ID for a taskset this command creates. Defaults to the "
            "directory's saved project, HUD_DEFAULT_PROJECT, then your team default."
        ),
    ),
    *,
    link_target: Annotated[
        bool, typer.Option("--link", help="Save the taskset as the directory's default")
    ] = False,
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
    archive = _given_archive(paths)
    try:
        from hud.integrations.harbor.bundle import BundleError, read_archive, read_folders
    except ModuleNotFoundError as exc:
        raise CliError(
            "usage",
            f"Reading Harbor folders needs the harbor extra, which is not installed ({exc.name}).",
            suggestion="Install it: uv tool install 'hud[harbor]' (or pip install 'hud[harbor]').",
        ) from exc
    with tempfile.TemporaryDirectory(prefix="hud-upload-") as workdir:
        console.progress_message("Checking the folders...")
        try:
            bundle = (
                read_archive(archive, Path(workdir)) if archive is not None else read_folders(paths)
            )
        except BundleError as exc:
            raise CliError(
                "usage", str(exc), input={"paths": [str(path) for path in paths]}
            ) from exc

        async with PlatformClient() as platform:
            state = DirectoryState(await AuthScope.resolve(platform))
            link = state.load()
            default_name = archive.stem if archive is not None else paths[0].resolve().name
            target = await _resolve_target(
                platform, link, taskset=taskset, project=project, name=default_name
            )
            plan = _plan(target, bundle)
            _print_plan(target, bundle)
            if not bundle.tasks and not any(job.trials for job in bundle.jobs):
                raise CliError(
                    "usage",
                    "Nothing under the given paths can be uploaded; the notes above say why.",
                    input={"paths": [str(path) for path in paths]},
                )
            if dry_run:
                console.info("\n  --dry-run: nothing was sent to HUD")
                return {**plan, "dry_run": True}

            console.confirm_or_abort("Start the upload?", yes=yes, default=False)
            if isinstance(target.destination, str):
                taskset_id = target.destination
            else:
                created = await _create_taskset(platform, target.name, target.destination)
                taskset_id = str(created.id)
                plan["taskset"]["id"] = taskset_id
                console.success(f"Created taskset {created.name}")
            if link_target:
                state.update(DirectoryLink(taskset_id=uuid.UUID(taskset_id)))
            try:
                with console.stderr.status("Uploading") as status:
                    report = await import_bundle(
                        platform,
                        bundle,
                        taskset_id,
                        on_step=lambda step: status.update(f"Uploading: {step}"),
                    )
            except asyncio.CancelledError:
                console.info("Stopped; uploading the same folders again resumes the upload.")
                raise
            view = f"{platform.settings.web_url}/tasksets/{taskset_id}"

    _print_report(report)
    payload = {**plan, "report": report.model_dump(mode="json")}
    if report.error is not None:
        console.warning(
            f"The upload stopped while it tried to {report.error.step}: {report.error.message}"
        )
        console.hint("Upload the same folders again to resume it.")
        return Result(payload)
    console.success(_summary(report))
    console.info(f"Taskset: {view}")
    return payload


def _given_archive(paths: list[Path]) -> Path | None:
    archives = [path for path in paths if path.suffix.lower() == ".zip" and not path.is_dir()]
    if not archives:
        return None
    if len(paths) > 1:
        raise CliError(
            "usage",
            "Pass either one .zip or folders, not both or several zips.",
            input={"paths": [str(path) for path in paths]},
        )
    if not archives[0].is_file():
        raise FileNotFoundError(f"No such file: {archives[0]}")
    return archives[0]


def _taskset_name(ref: str) -> str:
    name = normalize_environment_name(ref, default="")
    if not name:
        raise CliError(
            "usage",
            f"{ref!r} cannot name a taskset.",
            suggestion="Pass --taskset <name>.",
            input={"taskset": ref},
        )
    return name


async def _resolve_target(
    platform: PlatformClient,
    link: DirectoryLink,
    *,
    taskset: str | None,
    project: str | None,
    name: str,
) -> _Target:
    given = taskset or (str(link.taskset_id) if link.taskset_id else name)
    ref = _taskset_name(given)
    record = await find_taskset(platform, ref)
    if record is None:
        placement = await Placement.resolve(platform, link, flag=project)
        placement.require_writable()
        return _Target(name=ref, destination=placement)

    if not record.can_edit:
        raise CliError(
            "permission_denied",
            f"You cannot edit taskset {record.name!r}, so nothing can be uploaded into it.",
            input={"taskset": given},
        )
    if project is not None and (await Project.resolve(platform, project)).id != str(
        record.project_id
    ):
        raise CliError(
            "usage",
            f"Taskset {record.name!r} is in another Project; --project only places a "
            "taskset this command creates.",
            input={"taskset": given, "project": project},
        )
    return _Target(name=record.name, destination=str(record.id))


async def _create_taskset(
    platform: PlatformClient, name: str, placement: Placement
) -> TasksetRecord:
    return await platform.post(
        "/tasksets",
        TasksetRecord,
        json={"name": name, "project_id": placement.project_id},
    )


def _notes(bundle: Bundle) -> list[tuple[str, str]]:
    problems: list[Problem] = [
        *bundle.skipped_tasks,
        *bundle.skipped_jobs,
        *(problem for job in bundle.jobs for problem in job.skipped_trials),
        *bundle.warnings,
    ]
    return [
        *((invalid.folder.path, invalid.reason) for invalid in bundle.invalid_tasks),
        *((problem.path, problem.reason) for problem in problems),
    ]


def _plan(target: _Target, bundle: Bundle) -> dict[str, Any]:
    existing_id = target.destination if isinstance(target.destination, str) else None
    return {
        "taskset": {"id": existing_id, "name": target.name, "created": existing_id is None},
        "tasks": [{"name": task.slug, "path": task.path} for task in bundle.tasks],
        "jobs": [
            {"name": job.name, "path": job.path, "trials": len(job.trials)} for job in bundle.jobs
        ],
        "notes": [{"path": path, "reason": reason} for path, reason in _notes(bundle)],
    }


def _print_plan(target: _Target, bundle: Bundle) -> None:
    if isinstance(target.destination, str):
        taskset = f"{target.name} ({target.destination})"
    else:
        taskset = f"{target.name} (new, in {target.destination.label})"
    trials = sum(len(job.trials) for job in bundle.jobs)
    plan = {
        "Taskset": taskset,
        "Tasks": f"{len(bundle.tasks)} task folder(s)",
        "Jobs": f"{len(bundle.jobs)} job(s) with {trials} finished trial(s)",
    }
    console.stderr.print(console.key_value_table(plan))
    _print_notes(_notes(bundle), out=console.stderr)


def _print_notes(notes: list[tuple[str, str]], *, out: Console) -> None:
    if not notes:
        return
    table = Table(title="Notes", title_justify="left")
    table.add_column("Path", style="cyan")
    table.add_column("Reason")
    for path, reason in notes:
        table.add_row(path, reason)
    out.print(table)


def _status(status: TaskStatus, text: str) -> Text:
    return Text(text, style=_STATUS_STYLE[status])


def _print_report(report: ImportReport) -> None:
    out = console.stdout
    if report.tasks:
        table = Table(title="Tasks", title_justify="left")
        table.add_column("Task", style="cyan")
        table.add_column("From", style="dim", overflow="fold")
        table.add_column("Version", justify="right")
        table.add_column("Status")
        for task in report.tasks:
            table.add_row(
                task.name,
                task.path if task.source == "bundle" and task.path else "HUD",
                str(task.build_version) if task.build_version is not None else "-",
                _status(task.status, task.status),
            )
        out.print(table)
    if report.jobs:
        table = Table(title="Jobs", title_justify="left")
        table.add_column("Job", style="cyan", overflow="fold")
        table.add_column("Trials")
        table.add_column("HUD job", style="blue", no_wrap=True)
        for job in report.jobs:
            counts: Counter[TaskStatus] = Counter(trial.status for trial in job.trials)
            trials = Text(", ").join(
                _status(status, f"{counts[status]} {status}")
                for status in _STATUS_STYLE
                if counts[status]
            )
            table.add_row(job.name or job.path, trials or "none", job.job_id or "-")
        out.print(table)
    _print_notes(
        [
            *((task.path or task.name, task.reason) for task in report.tasks if task.reason),
            *((job.path, job.reason) for job in report.jobs if job.reason),
            *(
                (trial.path, trial.reason)
                for job in report.jobs
                for trial in job.trials
                if trial.reason
            ),
            *((warning.path, warning.reason) for warning in report.warnings),
        ],
        out=out,
    )


def _summary(report: ImportReport) -> str:
    tasks = Counter(task.status for task in report.tasks)
    trials = Counter(trial.status for job in report.jobs for trial in job.trials)
    summary = (
        f"Uploaded {tasks['imported']} new task(s), updated {tasks['updated']} task(s), and "
        f"uploaded {trials['imported']} run(s) from {len(report.jobs)} job(s)"
    )
    if tasks["unchanged"] or trials["unchanged"]:
        summary += (
            f"; {tasks['unchanged']} task(s) and {trials['unchanged']} run(s) were already "
            "up to date"
        )
    left_out = sum(counts[status] for counts in (tasks, trials) for status in ("skipped", "failed"))
    if left_out:
        summary += f"; {left_out} item(s) skipped or refused, listed above"
    return summary
