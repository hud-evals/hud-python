from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
import uuid
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import httpx2
import typer
from pydantic import BaseModel, ConfigDict, Discriminator, RootModel, Tag
from rich.filesize import decimal
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from hud.cli import CLI, AuthScope, CliError, DirectoryLink, DirectoryState, Result, imports
from hud.cli.harbor_bundle import (
    IMPORT_FORMAT,
    REPORT_SCHEMAS,
    ExportBundle,
    ImportReport,
    TaskStatus,
    pack_bundle,
)
from hud.cli.project import Placement, Project
from hud.cli.tasksets import TasksetRecord, find_taskset
from hud.utils.exceptions import HudNetworkError, HudRequestError
from hud.utils.hud_console import HUDConsole
from hud.utils.naming import normalize_environment_name
from hud.utils.platform import Page, PlatformClient

hud_console = HUDConsole()

harbor_app = CLI(
    name="harbor",
    help="Import Harbor tasks and job runs into HUD tasksets, and export them back.",
    add_completion=False,
    rich_markup_mode="rich",
)

_STATUS_STYLE: dict[TaskStatus, str] = {
    "imported": "green",
    "updated": "cyan",
    "unchanged": "dim",
    "skipped": "yellow",
    "failed": "red",
}


class _UnreadReport(BaseModel):
    schema_version: str


def _report_schema(report: Any) -> str:
    schema = report.get("schema_version") if isinstance(report, dict) else None
    return "read" if schema in REPORT_SCHEMAS else "unread"


class _Report(
    RootModel[
        Annotated[
            Annotated[ImportReport, Tag("read")] | Annotated[_UnreadReport, Tag("unread")],
            Discriminator(_report_schema),
        ]
    ]
):
    pass


@dataclass(frozen=True)
class _Target:
    name: str
    id: str | None
    placement: Placement | None = None


_PAGE_LIMIT = 1000
_ARCHIVE_BATCH = 25
_ARCHIVE_POLL_SECONDS = 2.0
_ARCHIVE_TIMEOUT_SECONDS = 15 * 60
_DOWNLOAD_TIMEOUT = httpx2.Timeout(30.0, read=600.0)
_ENDED_TRACE_STATUSES = frozenset({"completed", "error", "cancelled"})

ArchiveStatus = Literal["queued", "running", "completed", "stopped", "failed", "cancelled"]


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


_R = TypeVar("_R", bound=_Record)


class _Grant(_Record):
    url: str
    method: str = "GET"
    headers: dict[str, str] = {}
    filename: str
    size_bytes: int
    sha256: str | None = None


class _TaskRow(_Record):
    id: str
    name: str
    external_id: str | None = None


class _JobRecord(_Record):
    id: str
    name: str | None = None


class _TraceRow(_Record):
    id: str
    status: str
    created_at: datetime


class _TraceArchive(_Record):
    trace_id: str
    status: ArchiveStatus
    summary: str | None = None
    error: str | None = None
    archive: _Grant | None = None


class _TraceArchives(_Record):
    archives: list[_TraceArchive]


@dataclass(frozen=True)
class _Rollout:
    job: _JobRecord
    trace: _TraceRow

    @property
    def job_name(self) -> str:
        return self.job.name or self.job.id


@dataclass(frozen=True)
class _LeftOut:
    kind: Literal["task", "rollout"]
    id: str
    name: str
    reason: str


@harbor_app.command(
    "import",
    help="""Import Harbor task folders and job runs into a taskset.

    [not dim]Each task folder becomes an environment and a task of the taskset; each job
    folder becomes a HUD job whose trials are traces of the tasks they ran. Runs of
    tasks imported earlier link to them, so a job can be imported on its own.
    Importing the same folders again resumes an import that stopped.

    Examples:
        hud harbor import ./tasks ./jobs/2026-10-01__12-00 --taskset tb2
        hud harbor import ./jobs/2026-10-02__09-00          # into the directory's taskset
        hud harbor import bundle.zip -t tb2 --no-wait --json
        hud harbor import ./tasks --dry-run[/not dim]""",
)
def import_command(
    paths: list[Path] = typer.Argument(
        ...,
        help="Harbor task, dataset, or job folders, or one .zip of them",
    ),
    taskset: str | None = typer.Option(
        None,
        "--taskset",
        "-t",
        help=(
            "Taskset name or ID to import into; a new name creates it. Defaults to the "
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
    wait: bool = typer.Option(
        True, "--wait/--no-wait", help="Follow the import until it ends and show its report"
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
    archive = _given_archive(paths)
    platform = PlatformClient.from_settings()
    state = DirectoryState(AuthScope.resolve(platform))
    link = state.load()
    import_format = _import_format(platform)
    default_name = archive.stem if archive else paths[0].resolve().name
    target = _resolve_target(platform, link, taskset=taskset, project=project, name=default_name)

    with tempfile.TemporaryDirectory(prefix="hud-harbor-") as workdir:
        if archive is None:
            bundle = Path(workdir) / f"{target.name}.zip"
            hud_console.progress_message("Packing the bundle...")
            file_count: int | None = pack_bundle(paths, bundle)
        else:
            bundle, file_count = archive, None
        size = bundle.stat().st_size
        if size > import_format.max_input_bytes:
            raise CliError(
                "usage",
                f"The bundle is {decimal(size)}; a Harbor import takes at most "
                f"{decimal(import_format.max_input_bytes)}.",
                suggestion=(
                    "Split the folders across several imports into the same taskset; job "
                    "runs link to tasks imported earlier."
                ),
            )
        plan = {
            "taskset": {"id": target.id, "name": target.name, "created": target.id is None},
            "bundle": {"filename": bundle.name, "files": file_count, "size_bytes": size},
        }
        _print_plan(target, bundle, file_count, size)
        if dry_run:
            hud_console.info("\n  --dry-run: nothing was uploaded")
            return {**plan, "dry_run": True}

        CLI.confirm_or_abort("Start the import?", yes=yes, default=False)
        if target.id is None:
            target = _create_taskset(platform, target)
            plan["taskset"]["id"] = target.id
            hud_console.success(f"Created taskset {target.name}")
        assert target.id is not None
        if link_target:
            state.update(DirectoryLink(taskset_id=uuid.UUID(target.id)))
        file_id = _upload(platform, bundle)

    imported = imports.start_import(
        platform, format=IMPORT_FORMAT, file_id=file_id, taskset_id=target.id
    )
    hud_console.success(f"Started import {imported.id}")
    if not wait:
        hud_console.hint(f"Follow it with: hud harbor report {imported.id} --wait")
        return {**plan, "import": imported.model_dump(mode="json"), "report": None}
    return _conclude(platform, imported, plan)


@harbor_app.command(
    "imports",
    help="""List recent Harbor imports, newest first.

    [not dim]Examples:
        hud harbor imports
        hud harbor imports --taskset tb2
        hud harbor imports --json[/not dim]""",
)
def imports_command(
    taskset: str | None = typer.Option(
        None, "--taskset", "-t", help="Only imports into this taskset (name or ID)"
    ),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=100, help="Max rows to show"),
    quiet: bool = typer.Option(
        False, "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
    ),
) -> Any:
    platform = PlatformClient.from_settings()
    taskset_id = None
    if taskset is not None:
        record = find_taskset(platform, str(_taskset_ref(taskset)))
        if record is None:
            raise CliError("not_found", f"Taskset not found: {taskset}", input={"taskset": taskset})
        taskset_id = str(record.id)
    found, total = imports.list_imports(
        platform, format=IMPORT_FORMAT, taskset_id=taskset_id, limit=limit
    )
    payload = {"imports": [item.model_dump(mode="json") for item in found], "total": total}
    if quiet:
        for item in found:
            typer.echo(item.id)
        return payload
    if not found:
        hud_console.stdout.print("[yellow]No Harbor imports found.[/yellow]")
        return payload

    table = Table()
    table.add_column("Import ID", style="blue", no_wrap=True)
    table.add_column("Status")
    table.add_column("Started", style="dim", no_wrap=True)
    for item in found:
        table.add_row(item.id, item.status, item.created_at.strftime("%Y-%m-%d %H:%M"))
    hud_console.stdout.print(table)
    if total > len(found):
        hud_console.stdout.print(
            f"[dim]Showing {len(found)} of {total}; raise --limit for more[/dim]"
        )
    hud_console.stdout.print(
        "[dim]Tip: hud harbor report <import-id> to see what an import did[/dim]"
    )
    return payload


@harbor_app.command(
    "report",
    help="""Show what a Harbor import did with each task, job, and trial.

    [not dim]Examples:
        hud harbor report <import-id>
        hud harbor report <import-id> --wait
        hud harbor report <import-id> --json[/not dim]""",
)
def report_command(
    import_id: str = typer.Argument(..., help="Import ID (see hud harbor imports)"),
    wait: bool = typer.Option(False, "--wait", help="Follow a running import until it ends"),
) -> Any:
    platform = PlatformClient.from_settings()
    imported = _get_import(platform, import_id)
    if not imported.ended and not wait:
        hud_console.info(f"The import is {imported.status}; its report is published when it ends.")
        hud_console.hint(f"Follow it with: hud harbor report {imported.id} --wait")
        return {"import": imported.model_dump(mode="json"), "report": None}
    return _conclude(platform, imported, {})


@harbor_app.command(
    "cancel",
    help="""Cancel a Harbor import.

    [not dim]What it imported before stopping stays in HUD; importing the same
    folders again resumes it.

    Examples:
        hud harbor cancel <import-id>
        hud harbor cancel <import-id> --yes --json
        hud harbor cancel <import-id> --dry-run --json[/not dim]""",
)
def cancel_command(
    import_id: str = typer.Argument(..., help="Import ID (see hud harbor imports)"),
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
    platform = PlatformClient.from_settings()
    imported = _get_import(platform, import_id)
    if imported.ended:
        hud_console.info(f"The import already ended: {imported.status}")
        return imported.model_dump(mode="json")
    if dry_run:
        hud_console.info(f"--dry-run: would cancel import {imported.id}")
        return {"dry_run": True, "action": "cancel_import", "import_id": imported.id}
    CLI.confirm_or_abort(f"Cancel import {imported.id}?", yes=yes, default=False)
    imported = imports.cancel_import(platform, imported.id)
    hud_console.success("Cancellation requested")
    return imported.model_dump(mode="json")


@harbor_app.command(
    "export",
    help="""Export a taskset's tasks and jobs' rollouts as one Harbor bundle zip.

    [not dim]Each task becomes a folder under tasks/, and each job a folder under jobs/
    whose trials are its ended rollouts, the same zip the web app's Export
    downloads. Rollouts are converted to Harbor trials on HUD; a rollout run by
    Harbor's oracle agent becomes a trial without a trajectory. Tasks and
    rollouts HUD cannot export are left out and listed, and the command then
    exits 1.

    Examples:
        hud harbor export tb2                         # every task of the taskset
        hud harbor export tb2 --job <job-id>          # tasks and one job's trials
        hud harbor export --job <job-id> --job <job-id> -o runs.zip
        hud harbor export tb2 --json[/not dim]""",
)
def export_command(
    taskset: str | None = typer.Argument(None, help="Taskset name or ID whose tasks to export"),
    jobs: list[str] = typer.Option(
        [], "--job", "-j", help="Job ID whose rollouts to export as a Harbor job (repeatable)"
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Zip to write. Defaults to hud-export-<date>-<time>.zip in this directory.",
    ),
) -> Any:
    if taskset is None and not jobs:
        raise CliError(
            "usage",
            "Nothing to export.",
            suggestion="Pass a taskset, --job <job-id>, or both.",
        )
    destination = output or Path(datetime.now().strftime("hud-export-%Y-%m-%d-%H%M%S.zip"))
    if destination.exists():
        raise CliError(
            "usage",
            f"{destination} already exists.",
            suggestion="Pass --output with a new path.",
            input={"output": str(destination)},
        )
    platform = PlatformClient.from_settings()
    tasks = _taskset_tasks(platform, taskset) if taskset is not None else []
    rollouts = [
        rollout for job_id in dict.fromkeys(jobs) for rollout in _job_rollouts(platform, job_id)
    ]
    if not tasks and not rollouts:
        raise CliError(
            "not_found",
            "The taskset has no tasks and the jobs have no rollouts.",
            input={"taskset": taskset, "jobs": jobs},
        )

    left_out = _request_trial_archives(platform, rollouts)
    left_out_ids = {item.id for item in left_out}
    exported_tasks: list[dict[str, str]] = []
    exported_jobs: Counter[tuple[str, str]] = Counter()
    with tempfile.TemporaryDirectory(prefix="hud-harbor-") as workdir:
        bundle_path = Path(workdir) / destination.name
        with zipfile.ZipFile(bundle_path, "w") as archive:
            bundle = ExportBundle(archive)
            for task in tasks:
                name = task.external_id or task.name
                try:
                    grant = platform.get(f"/tasks/{task.id}/archive", _Grant)
                except HudRequestError as exc:
                    if exc.status_code != 409:
                        raise
                    left_out.append(_LeftOut("task", task.id, name, exc.message))
                    continue
                folder = bundle.add_task(name, _download(grant, Path(workdir)))
                exported_tasks.append({"task_id": task.id, "folder": folder})
            for rollout in rollouts:
                if rollout.trace.id in left_out_ids:
                    continue
                current = platform.get(f"/trace/{rollout.trace.id}/archive", _TraceArchive)
                grant = current.archive if current.status == "completed" else None
                if grant is None:
                    reason = _archive_reason(current) or "The export restarted before its download"
                    left_out.append(_LeftOut("rollout", rollout.trace.id, rollout.job_name, reason))
                    continue
                folder = bundle.add_trial(
                    job_id=rollout.job.id,
                    job_name=rollout.job_name,
                    started_at=rollout.trace.created_at,
                    tarball=_download(grant, Path(workdir)),
                )
                exported_jobs[(rollout.job.id, folder)] += 1
            bundle.finish()
        if not exported_tasks and not exported_jobs:
            _print_left_out(left_out)
            raise CliError("failure", "Nothing could be exported, so no zip was written.")
        size = bundle_path.stat().st_size
        shutil.move(bundle_path, destination)

    _print_left_out(left_out)
    trials = sum(exported_jobs.values())
    hud_console.success(
        f"Saved {destination} ({_count(len(exported_tasks), 'task')}, "
        f"{_count(trials, 'trial')}, {decimal(size)})"
    )
    payload = {
        "output": str(destination),
        "size_bytes": size,
        "tasks": exported_tasks,
        "jobs": [
            {"job_id": job_id, "folder": folder, "trials": count}
            for (job_id, folder), count in exported_jobs.items()
        ],
        "left_out": [
            {"kind": item.kind, "id": item.id, "name": item.name, "reason": item.reason}
            for item in left_out
        ],
    }
    return Result(payload) if left_out else payload


def _taskset_tasks(platform: PlatformClient, taskset: str) -> list[_TaskRow]:
    record = find_taskset(platform, taskset)
    if record is None:
        raise CliError("not_found", f"Taskset not found: {taskset}", input={"taskset": taskset})
    return _all_pages(platform, f"/tasksets/{record.id}/tasks", Page[_TaskRow])


def _job_rollouts(platform: PlatformClient, job_id: str) -> list[_Rollout]:
    try:
        job = platform.get(f"/jobs/{uuid.UUID(job_id)}", _JobRecord)
    except HudRequestError as exc:
        raise CliError.from_http(exc, resource="Job", input={"job": job_id}) from exc
    traces = _all_pages(platform, f"/jobs/{job.id}/traces", Page[_TraceRow])
    live = [trace for trace in traces if trace.status not in _ENDED_TRACE_STATUSES]
    if live:
        raise CliError(
            "conflict",
            f"Job {job.name or job.id} has {len(live)} rollouts that have not ended.",
            suggestion="Export the job once its rollouts end, or cancel them.",
            input={"job": job_id},
        )
    return [_Rollout(job, trace) for trace in traces]


def _all_pages(platform: PlatformClient, path: str, reply: type[Page[_R]]) -> list[_R]:
    items: list[_R] = []
    while True:
        page = platform.get(path, reply, params={"limit": _PAGE_LIMIT, "offset": len(items)})
        items.extend(page.items)
        if not page.items or len(items) >= page.total:
            return items


def _request_trial_archives(platform: PlatformClient, rollouts: list[_Rollout]) -> list[_LeftOut]:
    trace_ids = [rollout.trace.id for rollout in rollouts]
    job_names = {rollout.trace.id: rollout.job_name for rollout in rollouts}
    archives: dict[str, _TraceArchive] = {}
    for start in range(0, len(trace_ids), _ARCHIVE_BATCH):
        batch = trace_ids[start : start + _ARCHIVE_BATCH]
        reply = platform.post("/trace/archives", _TraceArchives, json={"trace_ids": batch})
        archives.update((archive.trace_id, archive) for archive in reply.archives)
    deadline = time.monotonic() + _ARCHIVE_TIMEOUT_SECONDS
    with hud_console.console.status("Converting rollouts to Harbor trials") as status:
        while pending := [trace_id for trace_id, a in archives.items() if not _ended(a)]:
            status.update(
                f"Converting rollouts to Harbor trials ({len(archives) - len(pending)} "
                f"of {len(archives)} done)"
            )
            if time.monotonic() >= deadline:
                raise CliError(
                    "timeout",
                    f"{len(pending)} rollouts were still converting after "
                    f"{_ARCHIVE_TIMEOUT_SECONDS // 60} minutes.",
                    suggestion="Run the export again; finished conversions are reused.",
                )
            time.sleep(_ARCHIVE_POLL_SECONDS)
            for trace_id in pending:
                archives[trace_id] = platform.get(f"/trace/{trace_id}/archive", _TraceArchive)
    return [
        _LeftOut("rollout", trace_id, job_names[trace_id], reason)
        for trace_id, archive in archives.items()
        if (reason := _archive_reason(archive)) is not None
    ]


def _ended(archive: _TraceArchive) -> bool:
    return archive.status not in {"queued", "running"}


def _archive_reason(archive: _TraceArchive) -> str | None:
    if archive.status == "completed":
        return None if archive.archive else "The export finished without a download link"
    if archive.status == "stopped":
        return archive.summary or "HUD cannot express this rollout as a Harbor trial"
    if archive.status in {"failed", "cancelled"}:
        return archive.error or f"The export was {archive.status}"
    return None


def _download(grant: _Grant, workdir: Path) -> Path:
    path = workdir / f"{uuid.uuid4().hex}-{Path(grant.filename).name}"
    digest = hashlib.sha256()
    received = 0
    with (
        Progress(
            TextColumn(f"Downloading {grant.filename}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=hud_console.console,
            transient=True,
        ) as progress,
        httpx2.Client(timeout=_DOWNLOAD_TIMEOUT) as client,
        client.stream(grant.method, grant.url, headers=grant.headers) as response,
        path.open("wb") as file,
    ):
        if response.is_error:
            raise HudNetworkError(
                f"Storage refused the download of {grant.filename}: HTTP {response.status_code}"
            )
        task = progress.add_task("download", total=grant.size_bytes)
        for chunk in response.iter_bytes():
            file.write(chunk)
            digest.update(chunk)
            received += len(chunk)
            progress.advance(task, len(chunk))
    if received != grant.size_bytes:
        raise HudNetworkError(
            f"{grant.filename} downloaded {received} of {grant.size_bytes} bytes; run the "
            "export again"
        )
    if grant.sha256 is not None and digest.hexdigest() != grant.sha256:
        raise HudNetworkError(f"{grant.filename} does not match its checksum; run the export again")
    return path


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _print_left_out(left_out: list[_LeftOut]) -> None:
    if not left_out:
        return
    table = Table(title="Left out", title_justify="left")
    table.add_column("Kind")
    table.add_column("Name", style="cyan")
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Reason")
    for item in left_out:
        table.add_row(item.kind, item.name, item.id, item.reason)
    hud_console.stdout.print(table)


def _import_format(platform: PlatformClient) -> imports.ImportFormat:
    try:
        formats = imports.list_formats(platform)
    except HudRequestError as exc:
        if exc.status_code != 404:
            raise
        formats = []
    for import_format in formats:
        if import_format.format == IMPORT_FORMAT:
            return import_format
    raise CliError(
        "not_found",
        f"Harbor import is not available on {platform.api_url}.",
        suggestion="Check HUD_API_URL.",
    )


def _given_archive(paths: list[Path]) -> Path | None:
    archives = [path for path in paths if path.suffix.lower() == ".zip" and not path.is_dir()]
    if not archives:
        return None
    if len(paths) > 1:
        raise CliError(
            "usage",
            "Pass either one .zip bundle or folders, not both or several zips.",
            input={"paths": [str(path) for path in paths]},
        )
    if not archives[0].is_file():
        raise FileNotFoundError(f"No such file: {archives[0]}")
    return archives[0]


def _taskset_ref(ref: str) -> uuid.UUID | str:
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
    given = taskset or (str(link.taskset_id) if link.taskset_id else name)
    ref = _taskset_ref(given)
    record = find_taskset(platform, str(ref))
    if record is None:
        if isinstance(ref, uuid.UUID):
            raise CliError(
                "not_found",
                f"Taskset {ref} is inaccessible or deleted.",
                suggestion="Pass --taskset <name> to import into a taskset by name.",
                input={"taskset": given},
            )
        placement = Placement.resolve(platform, link, flag=project)
        placement.require_writable()
        return _Target(name=ref, id=None, placement=placement)

    if not record.can_edit:
        raise CliError(
            "permission_denied",
            f"You cannot edit taskset {record.name!r}, so nothing can be imported into it.",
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


def _print_plan(target: _Target, bundle: Path, file_count: int | None, size: int) -> None:
    if target.placement is not None:
        taskset = f"{target.name} (new, in {target.placement.label})"
    else:
        taskset = f"{target.name} ({target.id})"
    contents = f"{file_count} files, {decimal(size)}" if file_count is not None else decimal(size)
    hud_console.key_value_table({"Taskset": taskset, "Bundle": f"{bundle.name} ({contents})"})


def _create_taskset(platform: PlatformClient, target: _Target) -> _Target:
    assert target.placement is not None
    record = platform.post(
        "/tasksets",
        TasksetRecord,
        json={"name": target.name, "project_id": target.placement.project_id},
    )
    return _Target(name=record.name, id=str(record.id))


def _upload(platform: PlatformClient, bundle: Path) -> str:
    with Progress(
        TextColumn("Uploading"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=hud_console.console,
        transient=True,
    ) as progress:
        task = progress.add_task("upload", total=bundle.stat().st_size)
        file_id = imports.upload_bundle(
            platform,
            bundle,
            format=IMPORT_FORMAT,
            content_type="application/zip",
            on_progress=lambda sent: progress.advance(task, sent),
        )
    hud_console.success(f"Uploaded {bundle.name}")
    return file_id


def _get_import(platform: PlatformClient, import_id: str) -> imports.Import:
    import_id = str(uuid.UUID(import_id))
    try:
        imported = imports.get_import(platform, import_id)
    except HudRequestError as exc:
        raise CliError.from_http(exc, resource="Import", input={"import_id": import_id}) from exc
    if imported.format != IMPORT_FORMAT:
        raise CliError(
            "usage",
            f"Import {import_id} is a {imported.format} import, not a Harbor import.",
            input={"import_id": import_id},
        )
    return imported


def _conclude(platform: PlatformClient, imported: imports.Import, plan: dict[str, Any]) -> Any:
    if not imported.ended:
        imported = _follow(platform, imported.id)
    report = _read_report(platform, imported)
    if report is not None:
        _print_report(report)
    _print_outcome(imported)
    payload = {
        **plan,
        "import": imported.model_dump(mode="json"),
        "report": report.model_dump(mode="json") if report else None,
    }
    return payload if imported.status == "completed" else Result(payload)


def _follow(platform: PlatformClient, import_id: str) -> imports.Import:
    try:
        with hud_console.console.status("Import queued") as status:

            def show(imported: imports.Import) -> None:
                elapsed = int((datetime.now(UTC) - imported.created_at).total_seconds())
                status.update(f"Import {imported.status} ({elapsed // 60}m {elapsed % 60:02d}s)")

            return imports.wait_for_import(platform, import_id, on_update=show)
    except KeyboardInterrupt:
        hud_console.info(
            f"Stopped following; the import keeps running. "
            f"Follow it again with: hud harbor report {import_id} --wait"
        )
        raise


def _read_report(platform: PlatformClient, imported: imports.Import) -> ImportReport | None:
    if not imported.publishes_report:
        return None
    published = imports.get_report(platform, imported.id, _Report)
    if published is None:
        return None
    report = published.root
    if isinstance(report, _UnreadReport):
        hud_console.warning(
            f"This hud version reads {' and '.join(REPORT_SCHEMAS)} reports, and the import "
            f"wrote {report.schema_version!r}; upgrade hud to see the report in detail."
        )
        return None
    return report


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

    left_out = [
        *((task.path or task.name, task.reason) for task in report.tasks if task.reason),
        *((job.path, job.reason) for job in report.jobs if job.reason),
        *(
            (trial.path, trial.reason)
            for job in report.jobs
            for trial in job.trials
            if trial.reason
        ),
        *((warning.path, warning.reason) for warning in report.warnings),
    ]
    if left_out:
        table = Table(title="Notes", title_justify="left")
        table.add_column("Path", style="cyan")
        table.add_column("Reason")
        for path, reason in left_out:
            table.add_row(path, reason)
        out.print(table)
    if report.error is not None:
        hud_console.warning(
            f"The import stopped while it tried to {report.error.step}: {report.error.message}"
        )


def _print_outcome(imported: imports.Import) -> None:
    if imported.status == "completed":
        hud_console.success(imported.summary or "Import completed")
    elif imported.status == "stopped":
        hud_console.warning(imported.summary or "The import stopped; rerun it to resume")
    elif imported.status == "cancelled":
        hud_console.warning("The import was cancelled; rerun it to resume")
    else:
        hud_console.warning(f"The import failed: {imported.error or 'no error was reported'}")
    hud_console.info(
        f"Imports: {PlatformClient.from_settings().web_url}/tasksets/{imported.taskset_id}/imports"
    )
