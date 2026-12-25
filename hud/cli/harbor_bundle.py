"""Packing Harbor folders into an import bundle and reading the import's report."""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import uuid
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence

IMPORT_FORMAT = "harbor"
# Stored v4 reports lack the ``updated`` task status and otherwise read as v5.
ReportSchema = Literal["harbor_import_report.v4", "harbor_import_report.v5"]
REPORT_SCHEMAS: tuple[ReportSchema, ...] = get_args(ReportSchema)

# Files only a Harbor task folder (task.toml) or job and trial folder (result.json) holds.
_HARBOR_FILES = frozenset({"task.toml", "result.json"})

ItemStatus = Literal["imported", "unchanged", "skipped", "failed"]
TaskStatus = Literal["imported", "updated", "unchanged", "skipped", "failed"]


class BundleError(ValueError):
    """The folders cannot be packed into a Harbor bundle."""


def pack_bundle(paths: Sequence[Path], destination: Path) -> int:
    """Zip each folder under its own name into ``destination``; returns how many files it holds.

    Files go in unchanged so the import computes Harbor's task digests. Like
    Harbor's packager, symlinked files are stored by content and symlinked
    folders are skipped. A folder that cannot be read raises its ``OSError``.
    """
    folders: dict[str, Path] = {}
    for path in paths:
        if not path.is_dir():
            raise BundleError(f"{path} is not a folder")
        name = path.resolve().name
        if not name:
            raise BundleError(f"{path} has no folder name to store it under")
        if name in folders:
            raise BundleError(
                f"{folders[name]} and {path} are both named {name!r}; "
                "a bundle holds one folder of each name"
            )
        folders[name] = path

    count = 0
    holds_harbor_files = False
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False
    ) as archive:
        for name, path in folders.items():
            root = path.resolve()
            for current, dirnames, filenames in os.walk(root, onerror=_raise):
                dirnames.sort()
                directory = Path(current)
                for filename in sorted(filenames):
                    file = directory / filename
                    if not file.is_file():
                        continue
                    member = PurePosixPath(name, file.relative_to(root).as_posix())
                    archive.write(file, member.as_posix())
                    count += 1
                    holds_harbor_files = holds_harbor_files or filename in _HARBOR_FILES
    if not holds_harbor_files:
        raise BundleError(
            "The folders hold no Harbor task folder (a folder with task.toml) "
            "and no Harbor job folder (a folder with result.json)"
        )
    return count


def _raise(error: OSError) -> None:
    raise error


_UNIX = 3
_REGULAR_FILE = 0o100000


@dataclass
class JobFolder:
    folder: str
    job_id: str | None
    name: str
    started_at: datetime
    trials: int = 0


class DownloadBundle:
    """Writes HUD task and rollout archives into one Harbor bundle zip."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self._archive = archive
        self._written_at = datetime.now().timetuple()[:6]
        self._paths: set[str] = set()
        self._task_folders: set[str] = set()
        self._job_folders: set[str] = set()
        self._jobs: dict[str | None, JobFolder] = {}
        self._ungrouped_id = str(uuid.uuid4())

    @property
    def jobs(self) -> list[JobFolder]:
        """Job folders in the order their first trial was added."""
        return list(self._jobs.values())

    def add_task(self, name: str, tarball: Path) -> str:
        """Add a task archive as ``tasks/<folder>``; returns the folder name."""
        with _open_tar(tarball) as tar:
            members = _files(tarball, tar)
            folder = _claim(self._task_folders, _folder_name(name, "task"))
            for path, member in members:
                self._copy(tar, member, f"tasks/{folder}/{path}")
        return folder

    def add_trial(
        self, *, job_id: str | None, job_name: str, started_at: datetime, tarball: Path
    ) -> None:
        """Add a rollout archive as a trial of ``jobs/<folder>``, one folder per job."""
        with _open_tar(tarball) as tar:
            members = _files(tarball, tar)
            roots = {PurePosixPath(path).parts[0] for path, _ in members}
            if len(roots) != 1 or any("/" not in path for path, _ in members):
                raise BundleError(
                    f"{tarball.name}: a rollout archive holds exactly one trial folder"
                )
            job = self._jobs.get(job_id)
            if job is None:
                folder = _claim(self._job_folders, _folder_name(job_name, "job"))
                job = self._jobs[job_id] = JobFolder(folder, job_id, job_name, started_at)
            job.started_at = min(job.started_at, started_at)
            job.trials += 1
            for path, member in members:
                self._copy(tar, member, f"jobs/{job.folder}/{path}")

    def finish(self) -> None:
        """Write each job folder's ``config.json`` and ``result.json``."""
        for job in self._jobs.values():
            self._write_json(f"jobs/{job.folder}/config.json", {"job_name": job.name})
            self._write_json(
                f"jobs/{job.folder}/result.json",
                {
                    "id": job.job_id or self._ungrouped_id,
                    "started_at": job.started_at.astimezone(UTC).isoformat(),
                    "n_total_trials": job.trials,
                    "stats": {},
                },
            )

    def _entry(self, path: str, mode: int) -> zipfile.ZipInfo:
        if path in self._paths:
            raise BundleError(f"Two archives both hold {path}")
        self._paths.add(path)
        info = zipfile.ZipInfo(path, self._written_at)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.create_system = _UNIX
        info.external_attr = (_REGULAR_FILE | mode) << 16
        return info

    def _copy(self, tar: tarfile.TarFile, member: tarfile.TarInfo, path: str) -> None:
        source = tar.extractfile(member)
        assert source is not None
        info = self._entry(path, member.mode & 0o777 or 0o644)
        with source, self._archive.open(info, "w", force_zip64=True) as target:
            shutil.copyfileobj(source, target)

    def _write_json(self, path: str, value: Any) -> None:
        self._archive.writestr(self._entry(path, 0o644), json.dumps(value, indent=2) + "\n")


def _open_tar(tarball: Path) -> tarfile.TarFile:
    try:
        return tarfile.open(tarball, "r:gz")
    except tarfile.TarError as exc:
        raise BundleError(f"{tarball.name} is not a gzipped tar archive: {exc}") from exc


def _files(tarball: Path, tar: tarfile.TarFile) -> list[tuple[str, tarfile.TarInfo]]:
    files: list[tuple[str, tarfile.TarInfo]] = []
    for member in tar.getmembers():
        if member.isdir():
            continue
        if not member.isfile():
            raise BundleError(f"{tarball.name}: {member.name} is not a regular file")
        files.append((_safe_path(tarball, member.name), member))
    if not files:
        raise BundleError(f"{tarball.name} holds no files")
    return files


def _safe_path(tarball: Path, name: str) -> str:
    parts = [part for part in name.split("/") if part not in {"", "."}]
    if name.startswith("/") or "\\" in name or ".." in parts or not parts:
        raise BundleError(f"{tarball.name}: unsafe path {name!r}")
    return "/".join(parts)


def _folder_name(name: str, fallback: str) -> str:
    leaf = name.rsplit("/", maxsplit=1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", leaf.strip())
    cleaned = re.sub(r"-+$", "", re.sub(r"^[-.]+", "", cleaned))
    return cleaned or fallback


def _claim(taken: set[str], name: str) -> str:
    candidate = name
    index = 2
    while candidate.lower() in taken:
        candidate = f"{name}-{index}"
        index += 1
    taken.add(candidate.lower())
    return candidate


class _Item(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ReportTask(_Item):
    """A task folder in the bundle, or a task in HUD that one of its trials ran."""

    name: str
    source: Literal["bundle", "hud"]
    path: str | None = None
    environment_id: str | None = None
    build_id: str | None = None
    build_version: int | None = None
    task_id: str | None = None
    status: TaskStatus
    reason: str | None = None


class ReportTrial(_Item):
    path: str
    status: ItemStatus
    name: str | None = None
    task: str | None = None
    trace_id: str | None = None
    reason: str | None = None


class ReportJob(_Item):
    path: str
    name: str | None = None
    job_id: str | None = None
    job_status: str | None = None
    status: ItemStatus
    reason: str | None = None
    trials: list[ReportTrial]


class ReportProblem(_Item):
    path: str
    reason: str


class ReportError(_Item):
    step: str
    message: str


class ImportReport(_Item):
    """The report a Harbor import publishes when it completes or stops."""

    schema_version: ReportSchema
    taskset_id: str
    tasks: list[ReportTask]
    jobs: list[ReportJob]
    warnings: list[ReportProblem]
    # Set when the import stopped, with the step it stopped at.
    error: ReportError | None = None
