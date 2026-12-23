from __future__ import annotations

import itertools
import math
import re
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from .compose import ComposeProject

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping
    from pathlib import Path

    from hud.eval.task import Task

SESSION_STATE_ROOT = PurePosixPath("/runtime/sessions")


def session_dir(session_id: str) -> PurePosixPath:
    """Raise ``ValueError`` unless ``session_id`` is one path component."""
    if not session_id or session_id in {".", ".."} or "/" in session_id or "\\" in session_id:
        raise ValueError("runtime session id must be a single path component")
    return SESSION_STATE_ROOT / session_id


READY_TIMEOUT_SECONDS = 300


class RuntimeGPU(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str | list[str] | None = Field(default=None, min_length=1)
    count: int = Field(default=1, ge=1)

    @property
    def acceptable_types(self) -> list[str]:
        if self.type is None:
            return []
        return [self.type] if isinstance(self.type, str) else self.type


class RuntimeTPU(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1)
    topology: str = Field(pattern=r"^[1-9]\d*(?:x[1-9]\d*)+$")


class RuntimeResources(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cpu: float | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, gt=0)
    storage_mb: int | None = Field(default=None, gt=0)
    gpu: RuntimeGPU | None = None
    os: str | None = Field(default=None, min_length=1)
    tpu: RuntimeTPU | None = None

    def require_support(self, provider: str, supported: set[str]) -> None:
        """Raise naming every resource set here that ``provider`` cannot honor."""
        unsupported = self.model_dump(exclude_none=True).keys() - supported
        unsupported.discard("storage_mb")
        if unsupported:
            fields = ", ".join(f"runtime_config.resources.{name}" for name in sorted(unsupported))
            raise ValueError(f"{provider} does not support {fields}")


class RuntimeLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    startup_timeout_s: int | None = Field(default=None, gt=0)
    run_timeout_s: int | None = Field(default=None, gt=0)


_VOLUME_PATH_SEGMENT = re.compile(r"(?!\.{1,2}\Z)[A-Za-z0-9._-]+")


class Volume(BaseModel):
    """A named volume, or ``sub_path`` inside it, mounted at ``path`` in the environment."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
    path: str = Field(max_length=255)
    sub_path: str | None = Field(default=None, max_length=512)
    mode: Literal["readonly"] = "readonly"

    @field_validator("path")
    @classmethod
    def _absolute_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.root != "/" or path == PurePosixPath("/") or ".." in path.parts:
            raise ValueError("path must be an absolute path other than /")
        if not all(_VOLUME_PATH_SEGMENT.fullmatch(part) for part in path.parts[1:]):
            raise ValueError("path segments may use only letters, digits, '.', '_' and '-'")
        return str(path)

    @field_validator("sub_path")
    @classmethod
    def _relative_sub_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        sub_path = value.removesuffix("/")
        if not all(_VOLUME_PATH_SEGMENT.fullmatch(part) for part in sub_path.split("/")):
            raise ValueError(
                "sub_path must be a relative path whose segments use only letters, digits, "
                "'.', '_' and '-', and none is '.' or '..'"
            )
        return sub_path


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str | None = Field(default=None, min_length=1)
    compose: ComposeProject | None = None
    resources: RuntimeResources | None = None
    limits: RuntimeLimits | None = None
    volumes: list[Volume] | None = Field(default=None, min_length=1, max_length=8)

    @model_validator(mode="after")
    def _separate_volume_paths(self) -> Self:
        paths = sorted(PurePosixPath(volume.path) for volume in self.volumes or ())
        for outer, inner in itertools.pairwise(paths):
            if inner == outer or outer in inner.parents:
                raise ValueError(f"volumes at {outer} and {inner} overlap")
        return self

    @model_serializer(mode="wrap")
    def _only_fields_set(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped = handler(self)
        return {
            name: dumped.get(name)
            for name, value in self
            if name in self.model_fields_set and (name in dumped or value is None)
        }

    @field_serializer("resources", "limits", when_used="json")
    def _serialize_options(
        self,
        value: RuntimeResources | RuntimeLimits | None,
        info: SerializationInfo,
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        return value.model_dump(
            mode=info.mode,
            exclude_none=True,
            exclude_unset=True,
            context=info.context,
        )

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        if self.image is not None and self.compose is not None:
            raise ValueError("runtime_config accepts either image or compose, not both")
        return self

    def with_overrides(self, override: RuntimeConfig | None) -> RuntimeConfig:
        if override is None:
            return self
        config = self.model_dump()
        changes = override.model_dump(exclude_unset=True)
        if override.image is not None:
            config["compose"] = None
        elif override.compose is not None:
            config["image"] = None
        return RuntimeConfig.model_validate(config | changes)


class Provider(Protocol):
    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]: ...


@dataclass(frozen=True)
class Runtime:
    url: str
    config: RuntimeConfig | None = None
    ready_timeout: float = field(default=READY_TIMEOUT_SECONDS, kw_only=True)
    headers: Mapping[str, str] = field(default_factory=dict, kw_only=True)

    transports_sessions: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if not 0 < self.ready_timeout < math.inf:
            raise ValueError("Runtime ready_timeout must be a positive, finite number of seconds")

    def __call__(self, task: Task) -> AbstractAsyncContextManager[Runtime]:
        return nullcontext(self)

    @asynccontextmanager
    async def snapshot_session(self, session_id: str) -> AsyncGenerator[Path | None]:
        session_dir(session_id)
        yield None

    async def restore_session(self, session_id: str, source: Path) -> None:
        session_dir(session_id)
