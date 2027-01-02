from __future__ import annotations

import json
import os
import stat
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from dirhash import dirhash
from harbor.environments.definition import require_agent_environment_definition
from harbor.models.job.config import JobConfig
from harbor.models.job.lock import TrialLock
from harbor.models.job.result import JobResult
from harbor.models.task.config import TaskConfig
from harbor.models.task.paths import TaskPaths
from harbor.models.task.task import Task
from harbor.models.trial.result import TrialResult
from harbor.publisher.packager import Packager
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_ERROR_LENGTH = 4_000
MAX_SUBSCORE_DEPTH = 32
TASK_CONFIG = "task.toml"
DIGEST_PREFIX = "sha256:"
_IGNORED_DIRS = frozenset({"__MACOSX"})
_UNIX_ZIP_SYSTEM = 3
_Model = TypeVar("_Model", bound=BaseModel)


class BundleError(ValueError):
    """Harbor folders that cannot be imported at all."""


@dataclass(frozen=True, slots=True)
class Problem:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class TaskFolder:
    slug: str
    path: str
    digest: str
    directory: Path
    files: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class InvalidTask:
    folder: TaskFolder
    reason: str


@dataclass(frozen=True, slots=True)
class Trial:
    external_id: str
    path: str
    task_digest: str | None
    task_name: str | None
    name: str | None
    agent_name: str | None
    agent_version: str | None
    model: str | None
    status: Literal["completed", "error"]
    reward: float | None
    evaluation_result: dict[str, Any] | None
    error: str | None
    start_time: datetime | None
    end_time: datetime | None
    trajectory: Path | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Job:
    external_id: str
    path: str
    name: str
    group_size: int
    metadata: dict[str, Any]
    trials: tuple[Trial, ...]
    skipped_trials: tuple[Problem, ...] = ()


@dataclass(frozen=True, slots=True)
class Bundle:
    """The Harbor task and job folders found under the given paths."""

    tasks: tuple[TaskFolder, ...]
    jobs: tuple[Job, ...]
    skipped_tasks: tuple[Problem, ...] = ()
    skipped_jobs: tuple[Problem, ...] = ()
    invalid_tasks: tuple[InvalidTask, ...] = ()
    warnings: tuple[Problem, ...] = ()


@dataclass(frozen=True, slots=True)
class _Root:
    prefix: PurePosixPath
    directory: Path

    def path_of(self, directory: Path) -> str:
        return (self.prefix / directory.relative_to(self.directory).as_posix()).as_posix()


def read_folders(paths: Sequence[Path]) -> Bundle:
    """Read Harbor task, dataset, and job folders, each shown under its own name."""
    roots: dict[str, _Root] = {}
    for path in paths:
        if not path.is_dir():
            raise BundleError(f"{path} is not a folder")
        directory = path.resolve()
        if not directory.name:
            raise BundleError(f"{path} has no folder name to show it under")
        if (same := roots.get(directory.name)) is not None:
            raise BundleError(
                f"{same.directory} and {directory} are both named {directory.name!r}; "
                "pass folders with different names"
            )
        roots[directory.name] = _Root(PurePosixPath(directory.name), directory)
    return _read(tuple(roots.values()))


def read_archive(archive: Path, workdir: Path) -> Bundle:
    """Unpack a .zip of Harbor folders into ``workdir`` and read it."""
    _unpack(archive, workdir)
    return _read((_Root(PurePosixPath(), workdir.resolve()),))


def _unpack(archive_path: Path, root: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            for member in members:
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                    raise BundleError(f"Unsafe path in {archive_path.name}: {member.filename!r}")
                if member.flag_bits & 0x1:
                    raise BundleError(
                        f"Encrypted entry in {archive_path.name}: {member.filename!r}"
                    )
            for member in members:
                extracted = Path(archive.extract(member, root))
                if (mode := _file_mode(member)) is not None:
                    extracted.chmod(mode)
    except zipfile.BadZipFile as exc:
        raise BundleError(f"{archive_path.name} is not a readable zip archive: {exc}") from exc
    except NotImplementedError as exc:
        raise BundleError(f"{archive_path.name} uses an unsupported zip feature: {exc}") from exc
    except OSError as exc:
        raise BundleError(
            f"{archive_path.name} could not be extracted: {exc.strerror or exc}"
        ) from exc


def _file_mode(member: zipfile.ZipInfo) -> int | None:
    if member.create_system != _UNIX_ZIP_SYSTEM:
        return None
    mode = member.external_attr >> 16
    if not stat.S_ISREG(mode):
        return None
    return stat.S_IMODE(mode) & 0o755 | 0o600


def _read(roots: tuple[_Root, ...]) -> Bundle:
    warnings: list[Problem] = []
    task_dirs: list[tuple[_Root, Path]] = []
    job_dirs: list[tuple[_Root, Path]] = []
    for root in roots:
        for current, dirnames, filenames in os.walk(root.directory):
            directory = Path(current)
            dirnames[:] = sorted(name for name in dirnames if name not in _IGNORED_DIRS)
            if TASK_CONFIG in filenames:
                task_dirs.append((root, directory))
                dirnames[:] = []
            elif _is_job_dir(directory, filenames):
                job_dirs.append((root, directory))
                dirnames[:] = []
            elif _is_trial_dir(filenames):
                warnings.append(
                    Problem(
                        root.path_of(directory),
                        "a trial outside its job folder; include the whole job folder",
                    ),
                )
                dirnames[:] = []

    if not task_dirs and not job_dirs:
        raise BundleError(
            f"There are no Harbor task folders (folders holding {TASK_CONFIG}) and no job "
            "folders (folders holding config.json and result.json, with a folder per trial)",
        )
    skipped_tasks: list[Problem] = []
    skipped_jobs: list[Problem] = []
    invalid_tasks: list[InvalidTask] = []
    tasks, copies = _task_folders(task_dirs, skipped_tasks, invalid_tasks)
    index = _TaskIndex(tasks + copies + tuple(task.folder for task in invalid_tasks), warnings)
    jobs = tuple(
        job
        for root, path in job_dirs
        if (job := _read_job(root, path, index, skipped_jobs)) is not None
    )
    return Bundle(
        tasks=tasks,
        jobs=jobs,
        skipped_tasks=tuple(skipped_tasks),
        skipped_jobs=tuple(skipped_jobs),
        invalid_tasks=tuple(invalid_tasks),
        warnings=tuple(warnings),
    )


class _TaskIndex:
    def __init__(self, tasks: tuple[TaskFolder, ...], warnings: list[Problem]) -> None:
        self._tasks = tasks
        self._warnings = warnings
        self._by_checksum: dict[str, str] | None = None

    def digest_for(self, lock_digest: str | None, checksum: str | None) -> str | None:
        if lock_digest is not None:
            return lock_digest
        if checksum is None:
            return None
        if self._by_checksum is None:
            self._by_checksum = {}
            for task in self._tasks:
                try:
                    self._by_checksum[dirhash(task.directory, "sha256")] = task.digest
                except (OSError, ValueError) as exc:
                    self._warnings.append(
                        Problem(
                            task.path,
                            "trials without lock.json cannot be matched to this task folder, "
                            f"which could not be checksummed: {exc}",
                        ),
                    )
        return self._by_checksum.get(checksum)


def _is_trial_dir(filenames: list[str]) -> bool:
    return "result.json" in filenames and "config.json" in filenames


def _is_job_dir(directory: Path, filenames: list[str]) -> bool:
    if not _is_trial_dir(filenames):
        return False
    return any(
        child.is_dir() and (child / "result.json").is_file() for child in directory.iterdir()
    )


def _task_folders(
    task_dirs: list[tuple[_Root, Path]],
    skipped: list[Problem],
    invalid: list[InvalidTask],
) -> tuple[tuple[TaskFolder, ...], tuple[TaskFolder, ...]]:
    by_digest: dict[str, TaskFolder] = {}
    copies: list[TaskFolder] = []
    by_slug: dict[str, TaskFolder] = {}
    for root, directory in task_dirs:
        path = root.path_of(directory)
        if path == ".":
            raise BundleError(f"Put each task in its own folder; the zip root holds {TASK_CONFIG}")
        try:
            content_hash, files = Packager.compute_content_hash(directory)
        except (OSError, ValueError) as exc:
            skipped.append(Problem(path, f"the task folder could not be read: {exc}"))
            continue
        task = TaskFolder(
            slug=directory.name,
            path=path,
            digest=f"{DIGEST_PREFIX}{content_hash}",
            directory=directory.resolve(),
            files=tuple(files),
        )
        if (refusal := _harbor_refusal(task)) is not None:
            invalid.append(InvalidTask(task, f"not a valid Harbor task: {refusal}"))
            continue
        if (same := by_digest.get(task.digest)) is not None:
            skipped.append(Problem(path, f"same content as {same.path}, which is imported"))
            copies.append(task)
            continue
        if (named := by_slug.get(task.slug)) is not None:
            raise BundleError(
                f"Task folders {named.path} and {path} share the name {task.slug!r} but differ"
            )
        by_digest[task.digest] = task
        by_slug[task.slug] = task
    return tuple(by_digest.values()), tuple(copies)


def _harbor_refusal(task: TaskFolder) -> str | None:
    paths = TaskPaths(task.directory)
    try:
        config = TaskConfig.model_validate_toml(paths.config_path.read_text())
        require_agent_environment_definition(
            paths.environment_dir, docker_image=config.environment.docker_image
        )
        Task(task.directory)
    except tomllib.TOMLDecodeError as exc:
        return f"{TASK_CONFIG} is not valid TOML: {exc}"
    except ValidationError as exc:
        return f"{TASK_CONFIG} does not match Harbor's task schema: {_schema_error(exc)}"
    except (OSError, ValueError, RuntimeError) as exc:
        return str(exc).replace(str(task.directory), task.path)
    return None


def _schema_error(exc: ValidationError) -> str:
    errors = exc.errors()
    first = errors[0]
    location = ".".join(str(part) for part in first["loc"])
    message = f"{location}: {first['msg']}" if location else first["msg"]
    if len(errors) > 1:
        message += f" (and {len(errors) - 1} more)"
    return message


def _read_job(
    root: _Root,
    directory: Path,
    index: _TaskIndex,
    skipped: list[Problem],
) -> Job | None:
    path = root.path_of(directory)
    try:
        result = _read_model(directory / "result.json", JobResult, "job result")
        config = _read_model(directory / "config.json", JobConfig, "job config")
    except BundleError as exc:
        skipped.append(Problem(path, str(exc)))
        return None
    external_id = str(result.id)

    trials: list[Trial] = []
    skipped_trials: list[Problem] = []
    for child in sorted(directory.iterdir()):
        if not child.is_dir() or not (child / "result.json").is_file():
            continue
        try:
            trial = _read_trial(root, child, index)
        except BundleError as exc:
            skipped_trials.append(Problem(root.path_of(child), str(exc)))
            continue
        if trial is not None:
            trials.append(trial)
        else:
            skipped_trials.append(Problem(root.path_of(child), "the trial has not finished"))

    given = config.model_fields_set
    return Job(
        external_id=external_id,
        path=path,
        name=(config.job_name if "job_name" in given else "").strip() or directory.name,
        group_size=config.n_samples,
        metadata={
            "source": "harbor",
            "harbor_job_id": external_id,
            "n_samples": config.n_samples,
            "agents": [
                agent.model_dump(mode="json", include={"name", "model_name"}, exclude_none=True)
                for agent in config.agents
            ]
            if "agents" in given
            else [],
            "started_at": result.started_at.isoformat(),
            "finished_at": result.finished_at.isoformat() if result.finished_at else None,
        },
        trials=tuple(trials),
        skipped_trials=tuple(skipped_trials),
    )


def _read_trial(root: _Root, directory: Path, index: _TaskIndex) -> Trial | None:
    result = _read_model(directory / "result.json", TrialResult, "trial result")
    if "id" not in result.model_fields_set:
        raise BundleError("result.json has no trial id")
    external_id = str(result.id)
    exception = result.exception_info
    if result.finished_at is None and exception is None and result.verifier_result is None:
        return None

    lock_path = directory / "lock.json"
    lock_digest = None
    if lock_path.is_file():
        lock_digest = _read_model(lock_path, TrialLock, "trial lock").task.digest
    task_digest = index.digest_for(lock_digest, _text(result.task_checksum))

    verifier_result = (
        result.verifier_result.model_dump(mode="json")
        if result.verifier_result is not None
        else None
    )
    reward_path = directory / "verifier" / "reward.json"
    verifier_reward = _read_json(reward_path) if reward_path.is_file() else None
    evaluation_result = _evaluation_result(verifier_result, verifier_reward)
    reward = _reward_from(evaluation_result)
    if reward is None:
        reward = _reward_from(verifier_result)

    trajectory_path = directory / "agent" / "trajectory.json"
    trajectory = trajectory_path if trajectory_path.is_file() else None
    agent_info = result.agent_info
    error = None
    if exception is not None:
        parts = [
            text
            for text in (
                _text(exception.exception_type),
                _text(exception.exception_message),
            )
            if text
        ]
        error = (": ".join(parts) or "Harbor trial failed")[:MAX_ERROR_LENGTH]

    return Trial(
        external_id=external_id,
        path=root.path_of(directory),
        task_digest=task_digest,
        task_name=_text(result.task_name),
        name=_text(result.trial_name),
        agent_name=_text(agent_info.name),
        agent_version=_text(agent_info.version),
        model=_model(result),
        status="error" if error else "completed",
        reward=reward,
        evaluation_result=evaluation_result,
        error=error,
        start_time=_aware(result.started_at),
        end_time=_aware(result.finished_at),
        trajectory=trajectory,
        metadata={
            "harbor_trial_id": external_id,
            "task_name": _text(result.task_name),
            "agent_result": result.agent_result.model_dump(
                mode="json",
                include={"n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd"},
                exclude_none=True,
            )
            if result.agent_result is not None
            else {},
        },
    )


def _model(result: TrialResult) -> str | None:
    reported = result.agent_info.model_info
    return _text(result.config.agent.model_name) or (
        _text(reported.name) if reported is not None else None
    )


def _read_model(path: Path, model: type[_Model], kind: str) -> _Model:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise BundleError(f"{path.name} is larger than {MAX_JSON_BYTES} bytes")
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise BundleError(f"{path.name} is not a Harbor {kind}: {_schema_error(exc)}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise BundleError(f"{path.name} is larger than {MAX_JSON_BYTES} bytes")
    try:
        value = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise BundleError(f"{path.name} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise BundleError(f"{path.name} is not a JSON object")
    return cast("dict[str, Any]", value)


def _optional_dict(value: object) -> dict[str, Any] | None:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


def _dict(value: object) -> dict[str, Any]:
    return _optional_dict(value) or {}


def _text(value: object) -> str | None:
    if isinstance(value, str) and (cleaned := value.strip()):
        return cleaned
    return None


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _reward_from(value: dict[str, Any] | None) -> float | None:
    if value is None:
        return None
    rewards = value.get("rewards")
    containers = [_dict(rewards), value] if isinstance(rewards, dict) else [value]
    for container in containers:
        for key in ("reward", "score"):
            if (reward := _number(container.get(key))) is not None:
                return reward
    return None


def _canonical_subscore(value: object, *, depth: int = 0) -> dict[str, Any] | None:
    if depth >= MAX_SUBSCORE_DEPTH or not isinstance(value, dict):
        return None
    item = cast("dict[str, Any]", value)
    name = item.get("name", item.get("subtask"))
    score = _number(item.get("value", item.get("score")))
    weight = _number(item.get("weight", 1.0))
    if not isinstance(name, str) or score is None or weight is None:
        return None
    normalized: dict[str, Any] = {"name": name, "value": score, "weight": weight}
    info = item.get("info", item.get("metadata"))
    if isinstance(info, dict):
        normalized["info"] = info
    children = item.get("children")
    if isinstance(children, list):
        normalized_children = [
            _canonical_subscore(child, depth=depth + 1) for child in cast("list[object]", children)
        ]
        if any(child is None for child in normalized_children):
            return None
        normalized["children"] = normalized_children
    return normalized


def _evaluation_result(
    verifier_result: dict[str, Any] | None,
    verifier_reward: dict[str, Any] | None,
) -> dict[str, Any] | None:
    source = verifier_reward if verifier_reward is not None else verifier_result
    if source is None:
        return None
    rewards = source.get("rewards")
    result = dict(_dict(rewards)) if isinstance(rewards, dict) else dict(source)
    transformed = result != source
    score = _number(result.get("score"))
    if "reward" not in result and score is not None:
        result["reward"] = score
        result.pop("score")
        transformed = True

    subscores = result.get("subscores")
    if isinstance(subscores, list):
        normalized = [_canonical_subscore(item) for item in cast("list[object]", subscores)]
        if all(item is not None for item in normalized):
            if normalized != subscores:
                result["subscores"] = normalized
                transformed = True
        else:
            result.pop("subscores")
            transformed = True

    additional_data = result.get("additional_data")
    if isinstance(additional_data, dict) and "info" not in result:
        result["info"] = additional_data
        transformed = True
    if transformed:
        result["raw"] = source
    return result
