from __future__ import annotations

import hashlib
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx2
import typer
from pydantic import BaseModel, ConfigDict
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

from hud.cli import CliError, Result
from hud.cli.harbor_bundle import BundleError, DownloadBundle
from hud.cli.tasksets import find_taskset
from hud.utils.exceptions import HudNetworkError, HudRequestError
from hud.utils.hud_console import HUDConsole
from hud.utils.platform import Page, PlatformClient

hud_console = HUDConsole()

_HARBOR = "harbor"
_UNGROUPED_JOB = "hud-export"
_PAGE_LIMIT = 1000
_ARCHIVE_BATCH = 25
_ARCHIVE_POLL_SECONDS = 2.0
_ARCHIVE_TIMEOUT_SECONDS = 15 * 60
_DOWNLOAD_TIMEOUT = httpx2.Timeout(30.0, read=600.0)
_ENDED_TRACE_STATUSES = frozenset({"completed", "error", "cancelled"})
_NAMES_SHOWN = 5

ArchiveStatus = Literal[
    "queued", "starting", "running", "cancelling", "completed", "stopped", "failed", "cancelled"
]
_ENDED_ARCHIVE_STATUSES = frozenset({"completed", "stopped", "failed", "cancelled"})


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
    latest_version_id: str | None = None


class _Origin(_Record):
    system: str


class _Environment(_Record):
    origin: _Origin | None = None


class _Version(_Record):
    environment: _Environment | None = None


class _TaskWithVersion(_Record):
    version: _Version


class _JobRecord(_Record):
    id: str
    name: str | None = None


class _TraceRow(_Record):
    id: str
    status: str
    created_at: datetime
    task_slug: str | None = None
    task_version_id: str | None = None


class _TraceInfo(_TraceRow):
    task_id: str | None = None
    job_id: str | None = None
    job_name: str | None = None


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
    job: _JobRecord | None
    trace: _TraceRow
    task_id: str | None = None

    @property
    def job_name(self) -> str:
        return (self.job.name or self.job.id) if self.job else _UNGROUPED_JOB


@dataclass(frozen=True)
class _LeftOut:
    kind: Literal["task", "rollout"]
    id: str
    name: str
    reason: str


def download_command(
    taskset: str | None = typer.Argument(None, help="Taskset name or ID whose tasks to download"),
    rollout_ids: list[str] = typer.Option(
        [], "--rollout", "-r", help="Rollout (trace) ID to download (repeatable)"
    ),
    jobs: list[str] = typer.Option(
        [], "--job", "-j", help="Job ID whose rollouts to download (repeatable)"
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Zip to write. Defaults to hud-download-<date>-<time>.zip in this directory.",
    ),
) -> Any:
    """Download a taskset's tasks and chosen rollouts as one zip.

    Only Harbor tasks can be downloaded for now, as a Harbor bundle, the same
    zip the web app's Export downloads. Each task becomes a folder under tasks/.
    Each rollout is converted to a Harbor trial on HUD and filed under jobs/, in
    a folder named for its job (hud-export for rollouts without a job); a rollout
    run by Harbor's oracle agent becomes a trial without a trajectory. --job
    picks every rollout of a job. A taskset or rollout of a HUD task is refused.
    Tasks and rollouts HUD cannot convert are left out and listed, and the
    command then exits 1.

    Examples:
        hud download tb2                       # every task of the taskset
        hud download tb2 --job <job-id>        # its tasks and a job's rollouts
        hud download -r <trace-id> -r <trace-id> -o runs.zip
        hud download tb2 --json
    """
    if taskset is None and not rollout_ids and not jobs:
        raise CliError(
            "usage",
            "Nothing to download.",
            suggestion="Pass a taskset, --rollout <trace-id>, --job <job-id>, or a mix.",
        )
    destination = output or Path(datetime.now().strftime("hud-download-%Y-%m-%d-%H%M%S.zip"))
    if destination.exists():
        raise CliError(
            "usage",
            f"{destination} already exists.",
            suggestion="Pass --output with a new path.",
            input={"output": str(destination)},
        )
    platform = PlatformClient.from_settings()
    tasks = _taskset_tasks(platform, taskset) if taskset is not None else []
    rollouts = _selected_rollouts(platform, rollout_ids, jobs)
    if not tasks and not rollouts:
        raise CliError(
            "not_found",
            "Nothing to download: the selection has no tasks and no rollouts.",
            input={"taskset": taskset, "jobs": jobs},
        )
    _require_harbor(platform, tasks, rollouts)

    left_out = _request_trial_archives(platform, rollouts)
    left_out_ids = {item.id for item in left_out}
    downloaded_tasks: list[dict[str, str]] = []
    try:
        archive = zipfile.ZipFile(destination, "x")
    except FileExistsError as exc:
        raise CliError(
            "usage",
            f"{destination} already exists.",
            suggestion="Pass --output with a new path.",
            input={"output": str(destination)},
        ) from exc
    try:
        with tempfile.TemporaryDirectory(prefix="hud-download-") as workdir, archive:
            bundle = DownloadBundle(archive)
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
                downloaded_tasks.append({"task_id": task.id, "folder": folder})
            for rollout in rollouts:
                if rollout.trace.id in left_out_ids:
                    continue
                current = platform.get(f"/trace/{rollout.trace.id}/archive", _TraceArchive)
                grant = current.archive if current.status == "completed" else None
                if grant is None:
                    reason = (
                        _archive_reason(current) or "The conversion restarted before its download"
                    )
                    left_out.append(_LeftOut("rollout", rollout.trace.id, rollout.job_name, reason))
                    continue
                bundle.add_trial(
                    job_id=rollout.job.id if rollout.job else None,
                    job_name=rollout.job_name,
                    started_at=rollout.trace.created_at,
                    tarball=_download(grant, Path(workdir)),
                )
            bundle.finish()
    except BundleError as exc:
        destination.unlink(missing_ok=True)
        raise CliError("failure", str(exc), input={"output": str(destination)}) from exc
    except BaseException:
        destination.unlink(missing_ok=True)
        raise

    saved = bool(downloaded_tasks or bundle.jobs)
    size = destination.stat().st_size if saved else 0
    if not saved:
        destination.unlink()
    _print_left_out(left_out)
    if saved:
        trials = sum(job.trials for job in bundle.jobs)
        hud_console.success(
            f"Saved {destination} ({_count(len(downloaded_tasks), 'task')}, "
            f"{_count(trials, 'trial')}, {decimal(size)})"
        )
    else:
        hud_console.error("Nothing could be downloaded, so no zip was written.")
    payload = {
        "output": str(destination) if saved else None,
        "format": _HARBOR,
        "size_bytes": size,
        "tasks": downloaded_tasks,
        "jobs": [
            {"job_id": job.job_id, "folder": job.folder, "trials": job.trials}
            for job in bundle.jobs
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


def _selected_rollouts(
    platform: PlatformClient, rollout_ids: list[str], jobs: list[str]
) -> list[_Rollout]:
    selected: dict[str, _Rollout] = {}
    for job_id in dict.fromkeys(jobs):
        for rollout in _job_rollouts(platform, job_id):
            selected.setdefault(rollout.trace.id, rollout)
    for trace_id in dict.fromkeys(rollout_ids):
        rollout = _rollout(platform, trace_id)
        selected.setdefault(rollout.trace.id, rollout)
    return list(selected.values())


def _rollout(platform: PlatformClient, trace_id: str) -> _Rollout:
    try:
        info = platform.get(f"/trace/{uuid.UUID(trace_id)}/info", _TraceInfo)
    except HudRequestError as exc:
        raise CliError.from_http(exc, resource="Rollout", input={"rollout": trace_id}) from exc
    if info.status not in _ENDED_TRACE_STATUSES:
        raise CliError(
            "conflict",
            f"Rollout {info.id} has not ended.",
            suggestion="Download the rollout once it ends, or cancel it.",
            input={"rollout": trace_id},
        )
    job = _JobRecord(id=info.job_id, name=info.job_name) if info.job_id else None
    return _Rollout(job, info, info.task_id)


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
            suggestion="Download the job once its rollouts end, or cancel them.",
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


def _require_harbor(
    platform: PlatformClient, tasks: list[_TaskRow], rollouts: list[_Rollout]
) -> None:
    hud_tasks = [
        task.external_id or task.name
        for task in tasks
        if task.latest_version_id is None
        or not _is_harbor(platform, task.id, task.latest_version_id)
    ]
    versions: dict[str, _Rollout] = {}
    for rollout in rollouts:
        if rollout.trace.task_version_id is None:
            hud_tasks.append(_task_label(rollout.trace))
        else:
            versions.setdefault(rollout.trace.task_version_id, rollout)
    for version_id, rollout in versions.items():
        task_id = rollout.task_id
        if task_id is None:
            task_id = platform.get(f"/trace/{rollout.trace.id}/info", _TraceInfo).task_id
        if task_id is None or not _is_harbor(platform, task_id, version_id):
            hud_tasks.append(_task_label(rollout.trace))
    if not hud_tasks:
        return
    shown = ", ".join(hud_tasks[:_NAMES_SHOWN])
    more = len(hud_tasks) - _NAMES_SHOWN
    raise CliError(
        "usage",
        f"Only Harbor tasks can be downloaded for now, and {_count(len(hud_tasks), 'HUD task')} "
        f"would be included: {shown}{f' and {more} more' if more > 0 else ''}.",
        suggestion="Download a taskset or rollouts of Harbor tasks.",
        input={"hud_tasks": hud_tasks},
    )


def _task_label(trace: _TraceRow) -> str:
    return trace.task_slug or f"the task of rollout {trace.id}"


def _is_harbor(platform: PlatformClient, task_id: str, version_id: str) -> bool:
    found = platform.get(f"/tasks/{task_id}/versions/{version_id}", _TaskWithVersion)
    environment = found.version.environment
    origin = environment.origin if environment is not None else None
    return origin is not None and origin.system == _HARBOR


def _request_trial_archives(platform: PlatformClient, rollouts: list[_Rollout]) -> list[_LeftOut]:
    trace_ids = [rollout.trace.id for rollout in rollouts]
    job_names = {rollout.trace.id: rollout.job_name for rollout in rollouts}
    archives: dict[str, _TraceArchive] = {}
    for start in range(0, len(trace_ids), _ARCHIVE_BATCH):
        batch = trace_ids[start : start + _ARCHIVE_BATCH]
        reply = platform.post("/trace/archives", _TraceArchives, json={"trace_ids": batch})
        archives.update((archive.trace_id, archive) for archive in reply.archives)
    deadline = time.monotonic() + _ARCHIVE_TIMEOUT_SECONDS
    with hud_console.console.status("Converting rollouts") as status:
        while pending := [trace_id for trace_id, a in archives.items() if not _ended(a)]:
            status.update(
                f"Converting rollouts ({len(archives) - len(pending)} of {len(archives)} done)"
            )
            if time.monotonic() >= deadline:
                raise CliError(
                    "timeout",
                    f"{len(pending)} rollouts were still converting after "
                    f"{_ARCHIVE_TIMEOUT_SECONDS // 60} minutes.",
                    suggestion="Run the download again; finished conversions are reused.",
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
    return archive.status in _ENDED_ARCHIVE_STATUSES


def _archive_reason(archive: _TraceArchive) -> str | None:
    if archive.status == "completed":
        return None if archive.archive else "The conversion finished without a download link"
    if archive.status == "stopped":
        return archive.summary or "HUD cannot express this rollout as a Harbor trial"
    if archive.status in {"failed", "cancelled"}:
        return archive.error or f"The conversion was {archive.status}"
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
            "download again"
        )
    if grant.sha256 is not None and digest.hexdigest() != grant.sha256:
        raise HudNetworkError(
            f"{grant.filename} does not match its checksum; run the download again"
        )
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
