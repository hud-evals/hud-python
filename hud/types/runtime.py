from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager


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

    @field_validator("root")
    @classmethod
    def _resolve_root(cls, value: Path, info: ValidationInfo) -> Path:
        return value if info.context is None else (info.context / value).resolve()

    @field_serializer("root", when_used="json")
    def _relative_root(self, value: Path, info: SerializationInfo) -> str:
        base = info.context
        return str(value if base is None else os.path.relpath(value.resolve(), base))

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
    resources: RuntimeResources | None = None
    limits: RuntimeLimits | None = None
    volumes: list[Volume] | None = Field(default=None, min_length=1, max_length=8)
    env: dict[str, str] | None = Field(
        default=None,
        description="Variables for the machine, saved and uploaded with the task as written; "
        "not for secrets",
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


class Runtime(ABC):
    """A machine that a run takes place on."""

    name: str
    config: RuntimeConfig

    @abstractmethod
    async def connect(self, port: int, /) -> Streams:
        """A connection to ``port``; ``OSError`` until it answers, ``RuntimeError`` once ended."""


class Provider(Protocol):
    """Makes the runtime ``name`` runs on: refuses it when called, starts it when entered."""

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]: ...
