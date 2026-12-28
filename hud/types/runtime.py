from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, Self, final, runtime_checkable

from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    PlainSerializer,
    SerializationInfo,
    ValidationInfo,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from .task import Task


def _read_path(path: Path, info: ValidationInfo) -> Path:
    return path if info.context is None else (info.context / path).resolve()


def _write_path(path: Path, info: SerializationInfo) -> str:
    return str(path if info.context is None else os.path.relpath(path.resolve(), info.context))


SavedPath = Annotated[
    Path, AfterValidator(_read_path), PlainSerializer(_write_path, when_used="json")
]


class RuntimeGPU(BaseModel, extra="forbid", frozen=True):
    type: str | list[str] | None = Field(default=None, min_length=1)
    count: int = Field(default=1, ge=1)


class RuntimeTPU(BaseModel, extra="forbid", frozen=True):
    type: str = Field(min_length=1)
    topology: str = Field(pattern=r"^[1-9]\d*(?:x[1-9]\d*)+$")


class RuntimeResources(BaseModel, extra="forbid", frozen=True):
    cpu: float | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, gt=0)
    storage_mb: int | None = Field(default=None, gt=0)
    gpu: RuntimeGPU | None = None
    os: str | None = Field(default=None, min_length=1)
    tpu: RuntimeTPU | None = None


class RuntimeLimits(BaseModel, extra="forbid", frozen=True):
    startup_timeout_s: int = Field(default=300, gt=0)
    run_timeout_s: int | None = Field(default=None, gt=0)


class Volume(BaseModel, extra="forbid", frozen=True):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
    path: str = Field(max_length=255, pattern=r"^/[A-Za-z0-9._/-]+$")
    sub_path: str | None = Field(
        default=None, max_length=512, pattern=r"^[A-Za-z0-9._-][A-Za-z0-9._/-]*$"
    )
    mode: Literal["readonly"] = "readonly"

    @field_validator("path", "sub_path")
    @classmethod
    def _names_every_folder(cls, value: str | None) -> str | None:
        if value is None:
            return None
        folders = value.removeprefix("/").removesuffix("/").split("/")
        if not {"", ".", ".."}.isdisjoint(folders):
            raise ValueError(f"{value!r} has an empty, '.' or '..' folder; name each folder")
        return value


class ComposeProject(BaseModel, extra="forbid", frozen=True):
    root: SavedPath
    file: str = "compose.yaml"
    image: str | None = None
    variables: dict[str, str] | None = Field(
        default=None,
        description="Values for the file's variables, over those of the environment it is read in",
    )

    @field_validator("file")
    @classmethod
    def _is_inside_root(cls, value: str) -> str:
        path = PurePosixPath(value)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Compose file {value!r} must name a file inside root")
        return path.as_posix()


class RuntimeConfig(BaseModel, extra="forbid", frozen=True):
    image: str | None = Field(default=None, min_length=1)
    compose: ComposeProject | None = None
    command: list[str] | None = Field(default=None, min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    resources: RuntimeResources | None = None
    limits: RuntimeLimits | None = None
    volumes: list[Volume] | None = Field(default=None, min_length=1, max_length=8)
    networks: dict[str, list[str] | None] = Field(
        default_factory=dict,
        description="The hosts to be reached under each name; everything for None",
    )

    @model_validator(mode="after")
    def _image_or_compose(self) -> Self:
        if self.image is not None and self.compose is not None:
            raise ValueError("runtime_config accepts either image or compose, not both")
        return self

    @model_validator(mode="after")
    def _volumes_apart(self) -> Self:
        paths = sorted(PurePosixPath(volume.path) for volume in self.volumes or ())
        for outer, inner in pairwise(paths):
            if inner.is_relative_to(outer):
                raise ValueError(
                    f"volumes at {outer} and {inner} overlap; mount each outside the other"
                )
        return self

    def with_overrides(self, override: RuntimeConfig | None) -> RuntimeConfig:
        if override is None:
            return self
        changes = {name: getattr(override, name) for name in override.model_fields_set}
        if override.image is not None:
            changes["compose"] = None
        elif override.compose is not None:
            changes["image"] = None
        return self.model_copy(update=changes)


Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]


class Provider(Protocol):
    """Refuses a task it cannot run when called; starts the runtime when entered."""

    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]: ...


@final
@dataclass(frozen=True, slots=True)
class Terminal:
    """The terminal a command runs in, which sends its errors to ``stdout`` too."""

    kind: str
    columns: int
    rows: int


@dataclass(frozen=True, slots=True)
class ProcessResult:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False


@final
@dataclass(frozen=True, slots=True)
class Process:
    """A command that runs in a runtime."""

    stdin: asyncio.StreamWriter
    stdout: asyncio.StreamReader
    stderr: asyncio.StreamReader
    wait: Callable[[], Awaitable[int]]

    async def finish(
        self,
        *,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> ProcessResult:
        """What it wrote and how it ended, or that it did not end within ``timeout``."""
        try:
            async with asyncio.timeout(timeout), asyncio.TaskGroup() as reading:
                stdout = reading.create_task(self.stdout.read())
                stderr = reading.create_task(self.stderr.read())
                self.stdin.write_eof()
                code = await self.wait()
        except TimeoutError:
            return ProcessResult(None, b"", b"", timed_out=True)
        return ProcessResult(code, stdout.result(), stderr.result())


class UnsafeFilesError(ValueError):
    """Files from a runtime that would land outside the folder they are copied to."""


class Runtime(ABC):
    """A machine a run takes place on: this one, a container, a Compose project or a sandbox."""

    name: str
    config: RuntimeConfig

    @abstractmethod
    def start(
        self,
        argv: Sequence[str],
        /,
        *,
        service: str = "main",
        user: str | int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AbstractAsyncContextManager[Process]:
        """Start ``argv``; leaving the block kills it and its process group if it still runs."""

    async def run(
        self,
        argv: Sequence[str],
        /,
        *,
        service: str = "main",
        user: str | int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> ProcessResult:
        """Run ``argv`` to its end, or to ``timeout``, which kills it."""
        async with self.start(argv, service=service, user=user, cwd=cwd, env=env) as process:
            return await process.finish(timeout=timeout)

    @abstractmethod
    async def copy_in(self, source: Path, target: str, /) -> None:
        """Copy a file, or what a folder holds, to the absolute path ``target`` there."""

    @abstractmethod
    async def copy_out(
        self, source: str, target: Path, /, *, service: str = "main", exclude: Sequence[str] = ()
    ) -> None:
        """Copy a file or folder to ``target``; ``FileNotFoundError`` when it isn't there."""

    @abstractmethod
    async def connect(self, port: int, /) -> Streams:
        """A connection to ``port`` there; one that ends at once may mean nothing listens yet."""

    @abstractmethod
    def relay(self, url: str, headers: Mapping[str, str], /) -> AbstractAsyncContextManager[str]:
        """An address at which it reaches ``url``, with ``headers`` it never sees added."""

    async def use_network(self, name: str, /) -> None:
        """Let it reach only what ``config.networks[name]`` lists, or everything for ``None``."""
        if self.config.networks[name] is not None:
            raise NotImplementedError(f"{self.name} cannot limit its network")


@runtime_checkable
class Shell(Protocol):
    """An agent's way into its runtime, for as long as its turn lasts."""

    def start(
        self,
        argv: Sequence[str],
        /,
        *,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AbstractAsyncContextManager[Process]:
        """Start ``argv``; leaving the block kills it if it still runs."""
        ...

    def relay(self, url: str, headers: Mapping[str, str], /) -> AbstractAsyncContextManager[str]:
        """An address at which the agent reaches ``url``, with ``headers`` it never sees added."""
        ...
