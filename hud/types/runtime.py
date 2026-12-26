from __future__ import annotations

from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import KW_ONLY, dataclass, field
from itertools import pairwise
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Final, Literal, Protocol, Self

from pydantic import BaseModel, Field, field_validator, model_validator

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .task import Task

CONTROL_PORT: Final = 8765
SESSION_STATE_ROOT = PurePosixPath("/runtime/sessions")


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
    root: Path
    file: str = "compose.yaml"
    service_access: bool = False

    @field_validator("file")
    @classmethod
    def _is_inside_root(cls, value: str) -> str:
        path = PureWindowsPath(value)
        if not path.parts or path.anchor or ".." in path.parts:
            raise ValueError(f"Compose file {value!r} must name a file inside root")
        return path.as_posix()


class RuntimeConfig(BaseModel, extra="forbid", frozen=True):
    image: str | None = Field(default=None, min_length=1)
    compose: ComposeProject | None = None
    resources: RuntimeResources | None = None
    limits: RuntimeLimits | None = None
    volumes: list[Volume] | None = Field(default=None, min_length=1, max_length=8)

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

    def with_paths(self, convert: Callable[[Path], Path]) -> RuntimeConfig:
        """This config with ``convert`` applied to its Compose project's root."""
        if (project := self.compose) is None:
            return self
        moved = project.model_copy(update={"root": convert(project.root)})
        return self.model_copy(update={"compose": moved})


class Provider(Protocol):
    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]: ...


class SessionFiles(Protocol):
    def snapshot(self, session_id: str, /) -> AbstractAsyncContextManager[Path | None]: ...

    async def restore(self, session_id: str, source: Path, /) -> None: ...


@dataclass(frozen=True, slots=True)
class Runtime:
    url: str
    config: RuntimeConfig | None = None
    _: KW_ONLY
    headers: Mapping[str, str] = field(default_factory=dict)
    sessions: SessionFiles | None = None

    def __call__(self, task: Task) -> AbstractAsyncContextManager[Runtime]:
        return nullcontext(self)
