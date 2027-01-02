"""``hud upload`` — check Harbor folders locally and upload them into a taskset."""

from __future__ import annotations

import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.table import Table

from hud.cli import CLI, AuthScope, CliError, DirectoryLink, DirectoryState, Result
from hud.cli.project import Placement, Project
from hud.cli.tasksets import TasksetRecord, find_taskset
from hud.integrations.harbor.importing import ImportReport, TaskStatus, import_bundle
from hud.settings import settings
from hud.utils.hud_console import HUDConsole
from hud.utils.naming import normalize_environment_name
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from rich.console import Console

    from hud.integrations.harbor.bundle import Bundle, Problem

hud_console = HUDConsole()

_STATUS_STYLE: dict[TaskStatus, str] = {
    "imported": "green",
    "updated": "cyan",
    "unchanged": "dim",
    "skipped": "yellow",
    "failed": "red",
}


@dataclass(frozen=True)
class _Target:
    """The taskset an upload writes to."""

    name: str
    # None for a taskset the upload creates, in ``placement``.
    id: str | None
    placement: Placement | None = None


def upload_command(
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
    link_target: bool = typer.Option(
        False, "--link", help="Save the taskset as the directory's default"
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
    """Upload Harbor tasks and job runs into a taskset.

    [not dim]Reads Harbor task, dataset, and job folders, or one .zip of them such as
    one hud download wrote, and checks them on this machine before anything is sent.
    Each task folder becomes an environment and a task of the taskset; each job folder
    becomes a HUD job whose trials are traces of the tasks they ran. Runs of tasks
    uploaded earlier link to them, so a job can be uploaded on its own. Uploading the
    same folders again resumes an upload that stopped. Needs Python 3.12 or later and
    the harbor extra.

    Examples:
        hud upload ./tasks ./jobs/2026-10-01__12-00 --taskset tb2
        hud upload ./jobs/2026-10-02__09-00          # into the directory's taskset
        hud upload hud-download-2026-12-15-120000.zip -t tb2 --yes --json
        hud upload ./tasks --dry-run[/not dim]
    """
    archive = _given_archive(paths)
    try:
        from hud.integrations.harbor.bundle import BundleError, read_archive, read_folders
    except ModuleNotFoundError as exc:
        raise CliError(
            "usage",
            "Reading Harbor folders needs Python 3.12 or later and the harbor extra, "
            f"which is not installed ({exc.name}).",
            suggestion="Install it: uv tool install 'hud[harbor]' --python 3.12",
        ) from exc
    with tempfile.TemporaryDirectory(prefix="hud-upload-") as workdir:
        hud_console.progress_message("Checking the folders...")
        try:
            bundle = (
                read_archive(archive, Path(workdir)) if archive is not None else read_folders(paths)
            )
        except BundleError as exc:
            raise CliError(
                "usage", str(exc), input={"paths": [str(path) for path in paths]}
            ) from exc

        platform = PlatformClient.from_settings()
        state = DirectoryState(AuthScope.resolve(platform))
        link = state.load()
        default_name = archive.stem if archive is not None else paths[0].resolve().name
        target = _resolve_target(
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
            hud_console.info("\n  --dry-run: nothing was sent to HUD")
            return {**plan, "dry_run": True}

        CLI.confirm_or_abort("Start the upload?", yes=yes, default=False)
        if target.id is None:
            target = _create_taskset(platform, target)
            plan["taskset"]["id"] = target.id
            hud_console.success(f"Created taskset {target.name}")
        assert target.id is not None
        if link_target:
            state.update(DirectoryLink(taskset_id=uuid.UUID(target.id)))
        try:
            with hud_console.console.status("Uploading") as status:
                report = import_bundle(
                    platform,
                    bundle,
                    target.id,
                    on_step=lambda step: status.update(f"Uploading: {step}"),
                )
        except KeyboardInterrupt:
            hud_console.info("Stopped; uploading the same folders again resumes the upload.")
            raise

    _print_report(report)
    payload = {**plan, "report": report.model_dump(mode="json")}
    if report.error is not None:
        hud_console.warning(
            f"The upload stopped while it tried to {report.error.step}: {report.error.message}"
        )
        hud_console.hint("Upload the same folders again to resume it.")
        return Result(payload)
    hud_console.success(_summary(report))
    hud_console.info(f"Taskset: {settings.hud_web_url.rstrip('/')}/tasksets/{target.id}")
    return payload


def _given_archive(paths: list[Path]) -> Path | None:
    """The zip to upload, when the command was given one."""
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


def _taskset_ref(ref: str) -> uuid.UUID | str:
    """``ref`` as a taskset ID, else as the taskset name HUD normalizes it to."""
    try:
        return uuid.UUID(ref)
    except ValueError:
        pass
    name = normalize_environment_name(ref, default="")
    if not name:
        raise CliError(
            "usage",
            f"{ref!r} cannot name a taskset.",
            suggestion="Pass --taskset <name>.",
            input={"taskset": ref},
        )
    return name


def _resolve_target(
    platform: PlatformClient,
    link: DirectoryLink,
    *,
    taskset: str | None,
    project: str | None,
    name: str,
) -> _Target:
    """The taskset named by ``--taskset``, the directory, or ``name``.

    An ID has to name an existing taskset; a name with no taskset is created.
    """
    given = taskset or (str(link.taskset_id) if link.taskset_id else name)
    ref = _taskset_ref(given)
    record = find_taskset(platform, str(ref))
    if record is None:
        if isinstance(ref, uuid.UUID):
            raise CliError(
                "not_found",
                f"Taskset {ref} is inaccessible or deleted.",
                suggestion="Pass --taskset <name> to upload into a taskset by name.",
                input={"taskset": given},
            )
        placement = Placement.resolve(platform, link, flag=project)
        placement.require_writable()
        return _Target(name=ref, id=None, placement=placement)

    if not record.can_edit:
        raise CliError(
            "permission_denied",
            f"You cannot edit taskset {record.name!r}, so nothing can be uploaded into it.",
            input={"taskset": given},
        )
    if project is not None and Project.resolve(platform, project).id != str(record.project_id):
        raise CliError(
            "usage",
            f"Taskset {record.name!r} is in another Project; --project only places a "
            "taskset this command creates.",
            input={"taskset": given, "project": project},
        )
    return _Target(name=record.name, id=str(record.id))


def _create_taskset(platform: PlatformClient, target: _Target) -> _Target:
    assert target.placement is not None
    record = platform.post(
        "/tasksets",
        TasksetRecord,
        json={"name": target.name, "project_id": target.placement.project_id},
    )
    return _Target(name=record.name, id=str(record.id))


def _notes(bundle: Bundle) -> list[tuple[str, str]]:
    """What under the given paths is left out, and why."""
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
    return {
        "taskset": {"id": target.id, "name": target.name, "created": target.id is None},
        "tasks": [{"name": task.slug, "path": task.path} for task in bundle.tasks],
        "jobs": [
            {"name": job.name, "path": job.path, "trials": len(job.trials)} for job in bundle.jobs
        ],
        "notes": [{"path": path, "reason": reason} for path, reason in _notes(bundle)],
    }


def _print_plan(target: _Target, bundle: Bundle) -> None:
    if target.placement is not None:
        taskset = f"{target.name} (new, in {target.placement.label})"
    else:
        taskset = f"{target.name} ({target.id})"
    trials = sum(len(job.trials) for job in bundle.jobs)
    hud_console.key_value_table(
        {
            "Taskset": taskset,
            "Tasks": f"{len(bundle.tasks)} task folder(s)",
            "Jobs": f"{len(bundle.jobs)} job(s) with {trials} finished trial(s)",
        }
    )
    _print_notes(_notes(bundle), out=hud_console.console)


def _print_notes(notes: list[tuple[str, str]], *, out: Console) -> None:
    if not notes:
        return
    table = Table(title="Notes", title_justify="left")
    table.add_column("Path", style="cyan")
    table.add_column("Reason")
    for path, reason in notes:
        table.add_row(path, reason)
    out.print(table)


def _status(status: TaskStatus) -> str:
    style = _STATUS_STYLE[status]
    return f"[{style}]{status}[/{style}]"


def _status_count(count: int, status: TaskStatus) -> str:
    style = _STATUS_STYLE[status]
    return f"[{style}]{count} {status}[/{style}]"


def _print_report(report: ImportReport) -> None:
    out = hud_console.stdout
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
                _status(task.status),
            )
        out.print(table)
    if report.jobs:
        table = Table(title="Jobs", title_justify="left")
        table.add_column("Job", style="cyan", overflow="fold")
        table.add_column("Trials")
        table.add_column("HUD job", style="blue", no_wrap=True)
        for job in report.jobs:
            counts: Counter[TaskStatus] = Counter(trial.status for trial in job.trials)
            trials = ", ".join(
                _status_count(counts[status], status) for status in _STATUS_STYLE if counts[status]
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
