from __future__ import annotations

import asyncio
import io
import json
import tarfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

import httpx2
from pydantic import BaseModel, ConfigDict

from hud.utils.exceptions import HudError, HudRequestError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from hud.cli.harbor_bundle import Bundle, Job, Problem, TaskFolder, Trial
    from hud.utils.platform import PlatformClient

EXTERNAL_SYSTEM = "harbor"
ItemStatus = Literal["imported", "unchanged", "skipped", "failed"]
TaskStatus = Literal["imported", "updated", "unchanged", "skipped", "failed"]
_RegisterOutcome = Literal["created", "existing"]
_UploadOutcome = Literal["created", "updated", "unchanged"]
_REFUSED_STATUSES = frozenset({400, 403, 404, 409, 413, 422})
_SKIPPED_TRAJECTORY_STATUSES = frozenset({413, 422})
_LOOKUP_BATCH = 1000
_STORAGE_TIMEOUT = httpx2.Timeout(600.0)


class _Item(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ReportTask(_Item):
    """A task folder that was given, or a task in HUD that one of the given trials ran."""

    name: str
    source: Literal["bundle", "hud"]
    path: str | None = None
    digest: str | None = None
    environment_id: str | None = None
    build_id: str | None = None
    build_version: int | None = None
    task_id: str | None = None
    status: TaskStatus
    reason: str | None = None


class ReportTrial(_Item):
    """A Harbor trial and the HUD trace it became."""

    path: str
    status: ItemStatus
    external_id: str | None = None
    name: str | None = None
    task: str | None = None
    trace_id: str | None = None
    reason: str | None = None


class ReportJob(_Item):
    """A Harbor job folder and the HUD job it became."""

    path: str
    external_id: str | None = None
    name: str | None = None
    job_id: str | None = None
    job_status: str | None = None
    status: ItemStatus
    reason: str | None = None
    trials: list[ReportTrial]


class ReportProblem(_Item):
    """Something under the given paths that was left out, and why."""

    path: str
    reason: str


class ReportError(_Item):
    """The step an upload stopped at."""

    step: str
    message: str


class UploadReport(_Item):
    """What an upload did with each task, job, and trial."""

    taskset_id: str
    tasks: list[ReportTask]
    jobs: list[ReportJob]
    warnings: list[ReportProblem]
    error: ReportError | None = None


class _Reply(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _Taskset(_Reply):
    project_id: str
    can_edit: bool


class _UploadTarget(_Reply):
    build_id: str
    upload_url: str


class _RegisteredBuild(_Reply):
    id: str
    registry_id: str
    version: int | None = None
    outcome: _RegisterOutcome
    status: str


class _UploadedTask(_Reply):
    task_id: str
    outcome: _UploadOutcome


class _UploadedTasks(_Reply):
    tasks: list[_UploadedTask]


class _Origin(_Reply):
    system: str
    external_id: str


class _LookupEnvironment(_Reply):
    id: str
    name: str
    project_id: str
    origin: _Origin | None = None


class _LookupBuild(_Reply):
    build_id: str
    content_digest: str
    version: int | None = None
    environment: _LookupEnvironment


class _Lookup(_Reply):
    builds: list[_LookupBuild]


class _ImportedTrace(_Reply):
    trace_id: str
    status: str


class _ImportedJob(_Reply):
    job_id: str
    status: str
    traces: list[_ImportedTrace]


class _FinishedJob(_Reply):
    status: str


class _StoppedError(Exception):
    def __init__(self, step: str, cause: str) -> None:
        super().__init__(f"{step}: {cause}")
        self.step = step
        self.cause = cause


@dataclass(frozen=True, slots=True)
class _HudTask:
    slug: str
    digest: str
    environment_id: str
    build_id: str
    build_version: int | None


@dataclass(slots=True)
class _TaskState:
    name: str
    source: Literal["bundle", "hud"]
    path: str | None = None
    digest: str | None = None
    environment_id: str | None = None
    build_id: str | None = None
    build_version: int | None = None
    task_id: str | None = None
    registration: _RegisterOutcome | None = None
    status: TaskStatus | None = None
    reason: str | None = None

    def report(self) -> ReportTask:
        status, reason = self.status, self.reason
        if status is None:
            status, reason = "skipped", "the upload stopped before the task joined the taskset"
        return ReportTask(
            name=self.name,
            source=self.source,
            path=self.path,
            digest=self.digest,
            environment_id=self.environment_id,
            build_id=self.build_id,
            build_version=self.build_version,
            task_id=self.task_id,
            status=status,
            reason=reason,
        )


@dataclass(slots=True)
class _JobState:
    path: str
    external_id: str | None = None
    name: str | None = None
    job_id: str | None = None
    job_status: str | None = None
    trials: list[ReportTrial] = field(default_factory=list[ReportTrial])
    status: ItemStatus | None = None
    reason: str | None = None

    def report(self) -> ReportJob:
        status, reason = self.status, self.reason
        if status is None:
            trial_statuses = {trial.status for trial in self.trials}
            if "imported" in trial_statuses:
                status = "imported"
            elif "unchanged" in trial_statuses:
                status = "unchanged"
            elif "failed" in trial_statuses:
                status, reason = "failed", "HUD refused every trial of the job it was sent"
            else:
                status, reason = "skipped", "no trial of the job could be imported"
        return ReportJob(
            path=self.path,
            external_id=self.external_id,
            name=self.name,
            job_id=self.job_id,
            job_status=self.job_status,
            status=status,
            reason=reason,
            trials=list(self.trials),
        )


async def upload_bundle(
    platform: PlatformClient,
    bundle: Bundle,
    taskset_id: str,
    *,
    on_step: Callable[[str], object] | None = None,
) -> UploadReport:
    """Upload Harbor folders into a taskset; uploading them again resumes where it stopped."""
    importer = _Importer(platform, bundle, taskset_id, on_step)
    try:
        await importer.run()
    except _StoppedError as exc:
        return importer.report(ReportError(step=exc.step, message=exc.cause))
    return importer.report(None)


def _describe(exc: HudError | httpx2.HTTPError) -> str:
    if isinstance(exc, HudError):
        return (exc.message or str(exc)).splitlines()[0]
    return f"storage transfer failed: {type(exc).__name__}"


def _reference(external_id: str) -> str:
    return f"{EXTERNAL_SYSTEM}:{external_id}"


def _task_status(registration: _RegisterOutcome | None, upload: _UploadOutcome) -> TaskStatus:
    if upload == "created":
        return "imported"
    if upload == "updated" or registration == "created":
        return "updated"
    return "unchanged"


class _Importer:
    def __init__(
        self,
        platform: PlatformClient,
        bundle: Bundle,
        taskset_id: str,
        on_step: Callable[[str], object] | None,
    ) -> None:
        self.platform = platform
        self.bundle = bundle
        self.taskset_id = taskset_id
        self._on_step = on_step
        self._project_id: str | None = None
        self.tasks: list[_TaskState] = [
            _TaskState(
                name=PurePosixPath(problem.path).name,
                source="bundle",
                path=problem.path,
                status="skipped",
                reason=problem.reason,
            )
            for problem in bundle.skipped_tasks
        ] + [
            _TaskState(
                name=invalid.folder.slug,
                source="bundle",
                path=invalid.folder.path,
                digest=invalid.folder.digest,
                status="skipped",
                reason=invalid.reason,
            )
            for invalid in bundle.invalid_tasks
        ]
        self.jobs: list[_JobState] = []
        self._skipped_jobs = [
            _JobState(path=problem.path, status="skipped", reason=problem.reason)
            for problem in bundle.skipped_jobs
        ]
        self._linkable: dict[str, str] = {}
        self._unlinkable: dict[str, str] = {
            invalid.folder.digest: (
                f"its task folder {invalid.folder.path} is not a valid Harbor task"
            )
            for invalid in bundle.invalid_tasks
        }
        self._superseded: dict[str, str] = {}

    def report(self, error: ReportError | None) -> UploadReport:
        return UploadReport(
            taskset_id=self.taskset_id,
            tasks=[task.report() for task in self.tasks],
            jobs=[job.report() for job in [*self.jobs, *self._skipped_jobs]],
            warnings=[
                ReportProblem(path=problem.path, reason=problem.reason)
                for problem in self.bundle.warnings
            ],
            error=error,
        )

    @contextmanager
    def _step(self, name: str) -> Generator[None]:
        if self._on_step is not None:
            self._on_step(name)
        try:
            yield
        except (HudError, httpx2.HTTPError) as exc:
            raise _StoppedError(name, _describe(exc)) from exc

    async def run(self) -> None:
        with self._step("read the taskset"):
            taskset = await self.platform.get(f"/tasksets/{self.taskset_id}", _Taskset)
        if not taskset.can_edit:
            raise _StoppedError("read the taskset", "your API key cannot edit this taskset")
        self._project_id = taskset.project_id
        items: list[dict[str, Any]] = []
        joining: list[_TaskState] = []
        for folder in self.bundle.tasks:
            task = await self._register_folder(folder)
            self.tasks.append(task)
            if task.build_id is not None:
                items.append(
                    {"name": task.name, "external_id": task.name, "build_id": task.build_id}
                )
                joining.append(task)
        for found in await self._find_in_hud():
            task = _TaskState(
                name=found.slug,
                source="hud",
                digest=found.digest,
                environment_id=found.environment_id,
                build_id=found.build_id,
                build_version=found.build_version,
            )
            self.tasks.append(task)
            items.append(
                {
                    "name": found.slug,
                    "external_id": found.slug,
                    "build_id": found.build_id,
                    "keep_existing": True,
                },
            )
            joining.append(task)
        if items:
            with self._step("add the tasks to the taskset"):
                uploaded = await self.platform.post(
                    "/tasks/upload",
                    _UploadedTasks,
                    json={"taskset_id": self.taskset_id, "tasks": items},
                )
            for task, result in zip(joining, uploaded.tasks, strict=True):
                task.task_id = result.task_id
                task.status = _task_status(task.registration, result.outcome)
        for job in self.bundle.jobs:
            state = _JobState(path=job.path, external_id=job.external_id, name=job.name)
            self.jobs.append(state)
            await self._import_job(job, state)

    async def _register_folder(self, folder: TaskFolder) -> _TaskState:
        task = _TaskState(name=folder.slug, source="bundle", path=folder.path, digest=folder.digest)
        with self._step(f"register task folder {folder.path}"):
            archive = await asyncio.to_thread(_tar_task_folder, folder)
            target = await self.platform.post("/builds/upload-url", _UploadTarget)
            response = await self.platform.http.put(
                target.upload_url,
                content=archive,
                headers={"Content-Type": "application/gzip"},
                timeout=_STORAGE_TIMEOUT,
            )
            if response.is_error:
                raise _StoppedError(
                    f"register task folder {folder.path}",
                    f"storage answered HTTP {response.status_code}",
                )
            try:
                build = await self.platform.post(
                    "/builds/register",
                    _RegisteredBuild,
                    json={
                        "name": folder.slug,
                        "external_id": _reference(folder.slug),
                        "build_id": target.build_id,
                        "project_id": self._project_id,
                        "content_digest": folder.digest,
                    },
                )
            except HudRequestError as exc:
                if exc.status_code not in _REFUSED_STATUSES:
                    raise
                task.status = "failed"
                task.reason = f"HUD refused the task folder: {_describe(exc)}"
                self._unlinkable[folder.digest] = f"HUD refused its task folder {folder.path}"
                return task
        task.environment_id = build.registry_id
        task.build_id = build.id
        task.build_version = build.version
        task.registration = build.outcome
        self._linkable[folder.digest] = folder.slug
        if build.status == "UPLOADED":
            with self._step(f"build task folder {folder.path}"):
                try:
                    await self.platform.post(
                        "/builds/trigger",
                        object,
                        json={
                            "source": "direct",
                            "registry_id": task.environment_id,
                            "build_id": task.build_id,
                        },
                    )
                except HudRequestError as exc:
                    if exc.status_code not in _REFUSED_STATUSES:
                        raise
                    task.reason = f"HUD did not start building the task folder: {_describe(exc)}"
        return task

    async def _find_in_hud(self) -> list[_HudTask]:
        wanted = sorted(
            {
                trial.task_digest
                for job in self.bundle.jobs
                for trial in job.trials
                if trial.task_digest is not None and trial.task_digest not in self._linkable
            },
        )
        found: dict[str, dict[str, _HudTask]] = {}
        elsewhere: dict[str, set[str]] = {}
        for start in range(0, len(wanted), _LOOKUP_BATCH):
            with self._step("look up tasks already in HUD"):
                response = await self.platform.post(
                    "/builds/lookup",
                    _Lookup,
                    json={"content_digests": wanted[start : start + _LOOKUP_BATCH]},
                )
            for match in response.builds:
                environment = match.environment
                origin = environment.origin
                if origin is None or origin.system != EXTERNAL_SYSTEM:
                    continue
                if environment.project_id != self._project_id:
                    elsewhere.setdefault(match.content_digest, set()).add(environment.name)
                    continue
                task = _HudTask(
                    slug=origin.external_id,
                    digest=match.content_digest,
                    environment_id=environment.id,
                    build_id=match.build_id,
                    build_version=match.version,
                )
                found.setdefault(task.digest, {}).setdefault(task.environment_id, task)
        for digest, names in elsewhere.items():
            if digest not in found:
                self._unlinkable[digest] = (
                    f"its task is in HUD environment {', '.join(sorted(names))}, which belongs "
                    "to a Project other than the taskset's"
                )

        resolved: list[_HudTask] = []
        for digest, by_environment in found.items():
            if len(by_environment) > 1:
                names = ", ".join(sorted(task.slug for task in by_environment.values()))
                self._unlinkable[digest] = f"its task is in several HUD environments ({names})"
                continue
            [task] = by_environment.values()
            self._unlinkable.pop(digest, None)
            self._linkable[digest] = task.slug
            resolved.append(task)

        bundle_slugs = {task.name for task in self.tasks if task.build_id is not None}
        newest: dict[str, _HudTask] = {}
        for task in resolved:
            current = newest.get(task.slug)
            if task.slug not in bundle_slugs and (
                current is None or (task.build_version or 0) > (current.build_version or 0)
            ):
                newest[task.slug] = task
        added = {task.digest for task in newest.values()}
        self._superseded = {task.digest: task.slug for task in resolved if task.digest not in added}
        return sorted(newest.values(), key=lambda task: task.slug)

    async def _import_job(self, job: Job, state: _JobState) -> None:
        state.trials.extend(_skipped_trial(problem) for problem in job.skipped_trials)
        trials: list[Trial] = []
        for trial in job.trials:
            reason = self._unlinkable_reason(trial)
            if reason is None:
                trials.append(trial)
            else:
                state.trials.append(
                    ReportTrial(
                        path=trial.path,
                        status="skipped",
                        external_id=trial.external_id,
                        name=trial.name,
                        reason=reason,
                    ),
                )
        for trial in trials:
            await self._import_trial(job, trial, state)
        if state.job_id is None:
            return
        with self._step(f"finish job {job.path}"):
            try:
                finished = await self.platform.post(
                    f"/jobs/import/{state.job_id}/finish", _FinishedJob
                )
            except HudRequestError as exc:
                if exc.status_code not in _REFUSED_STATUSES:
                    raise
                state.status = "failed"
                state.reason = f"HUD refused to finish the job: {_describe(exc)}"
                return
        state.job_status = finished.status

    def _unlinkable_reason(self, trial: Trial) -> str | None:
        digest = trial.task_digest
        if digest is None:
            return (
                "it has no lock.json and its task_checksum matches no task folder that was "
                f"given{self._changed_folder_hint(trial)}"
            )
        if digest in self._linkable:
            return None
        known = self._unlinkable.get(digest)
        if known is not None:
            return known
        task = repr(trial.task_name) if trial.task_name else "a task"
        return (
            f"it ran {task} ({digest}), which is neither a task folder that was given nor a "
            f"Harbor task in HUD{self._changed_folder_hint(trial)}"
        )

    def _changed_folder_hint(self, trial: Trial) -> str:
        if trial.task_name is None:
            return ""
        slug = trial.task_name.rsplit("/", 1)[-1]
        for folder in self.bundle.tasks:
            if folder.slug == slug and folder.digest != trial.task_digest:
                return f"; task folder {folder.path} differs from it, so it changed after the run"
        return ""

    async def _import_trial(self, job: Job, trial: Trial, state: _JobState) -> None:
        item = ReportTrial(
            path=trial.path,
            status="imported",
            external_id=trial.external_id,
            name=trial.name,
            task=self._linkable[trial.task_digest or ""],
        )
        with self._step(f"import trial {trial.path}"):
            try:
                started = await self.platform.post(
                    "/jobs/import",
                    _ImportedJob,
                    json={
                        "taskset_id": self.taskset_id,
                        "external_id": _reference(job.external_id),
                        "name": job.name,
                        "group_size": job.group_size,
                        "metadata": job.metadata,
                        "traces": [
                            {
                                "external_id": trial.external_id,
                                "task_digest": trial.task_digest,
                                "name": trial.name,
                                "agent": (
                                    {"name": trial.agent_name, "version": trial.agent_version}
                                    if trial.agent_name
                                    else None
                                ),
                                "model": trial.model,
                                "metadata": trial.metadata,
                            },
                        ],
                    },
                )
            except HudRequestError as exc:
                if exc.status_code not in _REFUSED_STATUSES:
                    raise
                superseded = self._superseded.get(trial.task_digest or "")
                hint = (
                    f" (it ran an earlier version of task {superseded!r} than the taskset holds)"
                    if superseded
                    else ""
                )
                item.status = "failed"
                item.reason = f"HUD refused the trace: {_describe(exc)}{hint}"
                state.trials.append(item)
                return
            state.job_id = started.job_id
            state.job_status = started.status
            [trace] = started.traces
            item.trace_id = trace.trace_id
            if trace.status == "running":
                await self._import_trace(started.job_id, trial, item)
            else:
                item.status = "unchanged"
        state.trials.append(item)

    async def _import_trace(self, job_id: str, trial: Trial, item: ReportTrial) -> None:
        trace_path = f"/jobs/import/{job_id}/traces/{item.trace_id}"
        if trial.trajectory is not None:
            try:
                trajectory = await asyncio.to_thread(_read_trajectory, trial.trajectory)
            except ValueError as exc:
                item.reason = f"its trajectory is not valid JSON, so the trace has none: {exc}"
            else:
                try:
                    await self.platform.post(f"{trace_path}/trajectory", object, json=trajectory)
                except HudRequestError as exc:
                    if exc.status_code not in _SKIPPED_TRAJECTORY_STATUSES:
                        raise
                    item.reason = (
                        f"HUD refused its trajectory, so the trace has none: {_describe(exc)}"
                    )
        try:
            await self.platform.post(
                f"{trace_path}/finish",
                object,
                json={
                    "status": trial.status,
                    "reward": trial.reward,
                    "evaluation_result": trial.evaluation_result,
                    "error": trial.error,
                    "start_time": trial.start_time.isoformat() if trial.start_time else None,
                    "end_time": trial.end_time.isoformat() if trial.end_time else None,
                },
            )
        except HudRequestError as exc:
            if exc.status_code not in _REFUSED_STATUSES:
                raise
            item.status = "failed"
            item.reason = f"HUD refused the trial's result: {_describe(exc)}"


def _skipped_trial(problem: Problem) -> ReportTrial:
    return ReportTrial(path=problem.path, status="skipped", reason=problem.reason)


def _tar_task_folder(task: TaskFolder) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for file in task.files:
            archive.add(file, arcname=file.relative_to(task.directory).as_posix(), recursive=False)
    return buffer.getvalue()


def _read_trajectory(path: Path) -> Any:
    return json.loads(path.read_bytes())
