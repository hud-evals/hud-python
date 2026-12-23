from __future__ import annotations

import itertools
import math
import os
import posixpath
import re
import shlex
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from .task import Task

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


class ComposeHealthcheck(BaseModel):
    model_config = ConfigDict(extra="allow")

    disable: bool | None = None
    test: list[str] | None = Field(default=None, min_length=1)
    interval: str | None = None
    timeout: str | None = None
    start_period: str | None = None
    start_interval: str | None = None
    retries: int | None = None


class ComposePort(BaseModel):
    model_config = ConfigDict(extra="allow")

    target: int
    protocol: str = "tcp"


class ComposeService(BaseModel):
    model_config = ConfigDict(extra="allow")

    image: str | None = None
    build: str | dict[str, Any] | None = None
    user: str | int | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    entrypoint: list[str] | None = None
    command: list[str] | None = None
    working_dir: str | None = None
    healthcheck: ComposeHealthcheck | None = None
    network_mode: str | None = None
    expose: list[str] = Field(default_factory=list)
    ports: list[ComposePort] = Field(default_factory=list)
    volumes: list[str | dict[str, Any]] = Field(default_factory=list)

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: Any) -> Any:
        if isinstance(value, list):
            environment: dict[str, str] = {}
            for item in value:
                if not isinstance(item, str) or "=" not in item:
                    raise ValueError("Compose environment entries must use KEY=VALUE")
                key, _, item_value = item.partition("=")
                environment[key] = item_value
            return environment
        if isinstance(value, dict):
            if any(item is None for item in value.values()):
                raise ValueError("Compose environment values cannot come from the host")
            return {
                key: str(item).lower() if isinstance(item, bool) else str(item)
                for key, item in value.items()
            }
        return value

    @field_validator("entrypoint", "command", mode="before")
    @classmethod
    def normalize_command(cls, value: Any) -> Any:
        return shlex.split(value) if isinstance(value, str) else value

    @field_validator("expose", mode="before")
    @classmethod
    def normalize_expose(cls, value: Any) -> Any:
        return [str(port) for port in value] if isinstance(value, list) else value

    @field_validator("ports", mode="before")
    @classmethod
    def normalize_ports(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        ports: list[Any] = []
        for item in value:
            if isinstance(item, int):
                ports.append({"target": item})
                continue
            if not isinstance(item, str):
                ports.append(item)
                continue
            address, separator, protocol = item.partition("/")
            if separator and protocol not in {"tcp", "udp"}:
                raise ValueError(f"unsupported Compose port protocol {protocol!r}")
            parts = address.rsplit(":", 2)
            target = parts[-1]
            if "-" in target or not target.isdigit():
                raise ValueError(f"unsupported Compose port syntax {item!r}")
            port: dict[str, Any] = {"target": int(target)}
            if separator:
                port["protocol"] = protocol
            if len(parts) >= 2:
                published = parts[-2]
                if published and ("-" in published or not published.isdigit()):
                    raise ValueError(f"unsupported Compose port syntax {item!r}")
                if published:
                    port["published"] = int(published)
            if len(parts) == 3:
                port["host_ip"] = parts[0]
            ports.append(port)
        return ports

    @property
    def argv(self) -> list[str]:
        if self.entrypoint is None or self.command is None:
            raise RuntimeError(f"image defaults were not resolved for {self.image!r}")
        return [*self.entrypoint, *self.command]

    @property
    def tcp_ports(self) -> set[int]:
        ports: set[int] = set()
        for exposed in self.expose:
            value, _, protocol = exposed.partition("/")
            if value.isdigit() and protocol in {"", "tcp"}:
                ports.add(int(value))
        ports.update(port.target for port in self.ports if port.protocol == "tcp")
        return ports

    def shell_command(self) -> str:
        command = shlex.join(self.argv)
        if self.working_dir:
            return f"cd {shlex.quote(self.working_dir)} && {command}"
        return command


class ComposeConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    services: dict[str, ComposeService]
    networks: dict[str, dict[str, Any] | None] = Field(default_factory=dict)

    def network_owner(self, service: str) -> str:
        """Service whose network namespace and published ports ``service`` uses."""
        seen: set[str] = set()
        current = service
        while True:
            if current in seen:
                raise ValueError(f"Compose network_mode service cycle includes {current!r}")
            seen.add(current)
            try:
                mode = self.services[current].network_mode
            except KeyError:
                raise ValueError(
                    f"Compose network_mode references unknown service {current!r}"
                ) from None
            if mode is None or not mode.startswith("service:"):
                return current
            current = mode.removeprefix("service:")

    def healthchecked_services(self) -> list[str]:
        """Services startup waits on: started by default and declaring a live healthcheck."""
        return [
            name
            for name, service in self.services.items()
            if service.healthcheck is not None
            and service.healthcheck.disable is not True
            and service.healthcheck.test != ["NONE"]
            and not (service.model_extra or {}).get("profiles")
            and (service.model_extra or {}).get("scale") != 0
        ]

    def with_project_directory(self, directory: str) -> ComposeConfig:
        """Relocate local Compose paths beneath an artifact directory."""
        prefix = posixpath.normpath(directory)
        if prefix == ".." or prefix.startswith(("/", "../")):
            raise ValueError("Compose project directory must stay inside the artifact")

        def relocate(path: str) -> str:
            if path.startswith("/") or "://" in path:
                raise ValueError(f"Compose path {path!r} is outside the artifact")
            source = posixpath.normpath(path)
            if source == ".." or source.startswith("../"):
                raise ValueError(f"Compose path {path!r} escapes its project directory")
            resolved = posixpath.normpath(posixpath.join(prefix, source))
            if resolved == ".." or resolved.startswith("../"):
                raise ValueError(f"Compose path {path!r} escapes the artifact")
            return f"./{resolved.removeprefix('./')}"

        document = self.model_dump(mode="json", exclude_none=True)
        services = document["services"]
        assert isinstance(services, dict)
        for raw_service in services.values():
            assert isinstance(raw_service, dict)
            build = raw_service.get("build")
            if isinstance(build, str):
                raw_service["build"] = relocate(build)
            elif isinstance(build, dict):
                context = build.get("context", ".")
                if not isinstance(context, str):
                    raise ValueError("Compose build context must be a path")
                build["context"] = relocate(context)
                additional_contexts = build.get("additional_contexts")
                if isinstance(additional_contexts, dict):
                    build["additional_contexts"] = {
                        name: (
                            value
                            if not isinstance(value, str) or value.startswith("service:")
                            else relocate(value)
                        )
                        for name, value in additional_contexts.items()
                    }
                elif additional_contexts is not None:
                    raise ValueError("Compose additional_contexts must be a mapping")

            for key in ("env_file", "label_file"):
                files = raw_service.get(key)
                if isinstance(files, str):
                    raw_service[key] = relocate(files)
                elif isinstance(files, list):
                    raw_service[key] = [
                        ({**item, "path": relocate(item["path"])})
                        if isinstance(item, dict) and isinstance(item.get("path"), str)
                        else relocate(item)
                        if isinstance(item, str)
                        else item
                        for item in files
                    ]

            volumes = raw_service.get("volumes")
            if isinstance(volumes, list):
                relocated_volumes: list[Any] = []
                for volume in volumes:
                    if isinstance(volume, str):
                        source, separator, target = volume.partition(":")
                        if separator:
                            if source.startswith("/"):
                                raise ValueError(
                                    f"Compose bind mount {source!r} is outside the artifact"
                                )
                            if source.startswith("."):
                                volume = f"{relocate(source)}:{target}"
                    elif isinstance(volume, dict) and volume.get("type") == "bind":
                        source = volume.get("source")
                        if isinstance(source, str):
                            volume = {**volume, "source": relocate(source)}
                    relocated_volumes.append(volume)
                raw_service["volumes"] = relocated_volumes

        for key in ("configs", "secrets"):
            resources = document.get(key)
            if isinstance(resources, dict):
                for resource in resources.values():
                    if isinstance(resource, dict) and isinstance(resource.get("file"), str):
                        resource["file"] = relocate(resource["file"])
        return ComposeConfig.model_validate(document)


class ComposeProjectRef(BaseModel):
    """Platform reference to a Compose file within an uploaded project."""

    model_config = ConfigDict(extra="forbid")

    compose_path: str


class ComposeProject(BaseModel):
    """A Compose recipe and the project data it may need at runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: Path | ComposeConfig
    root: Path | ComposeProjectRef | None = None
    service_access: bool | None = None

    @field_validator("document", "root", mode="before")
    @classmethod
    def resolve_local_path(cls, value: Any, info: ValidationInfo) -> Any:
        base = (info.context or {}).get("base_path")
        if isinstance(value, str) and isinstance(base, Path):
            return (base / value).resolve()
        return value

    @model_validator(mode="after")
    def validate_source(self) -> ComposeProject:
        if self.root is None:
            return self
        if isinstance(self.root, Path) != isinstance(self.document, Path):
            raise ValueError("Compose source and project root must use the same form")
        if isinstance(self.root, Path):
            assert isinstance(self.document, Path)
            try:
                self.document.resolve().relative_to(self.root.resolve())
            except ValueError:
                raise ValueError("Compose file must be inside its project root") from None
        return self

    @field_serializer("document", "root", when_used="json")
    def _relative_paths(
        self, value: Path | ComposeConfig | ComposeProjectRef | None, info: SerializationInfo
    ) -> dict[str, Any] | str | None:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json", exclude_none=True)
        base = (info.context or {}).get("base_path")
        if isinstance(value, Path) and isinstance(base, Path):
            return os.path.relpath(value.resolve(), base)
        return None if value is None else str(value)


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
