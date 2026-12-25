from __future__ import annotations

import contextlib
import json
import re
import shlex
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, cast

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from hud.types.runtime import SESSION_STATE_ROOT

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from hud.types.runtime import ComposeProject, RuntimeConfig

# Applied to every HUD environment, and default-allow on purpose: Workspace's bwrap
# sessions need the namespace and mount syscalls; unrelated kernel interfaces stay denied.
SECCOMP_PROFILE = Path(__file__).parent / "docker-seccomp.json"

_COMPOSE_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ComposeUnboundVariableError(ValueError):
    """A Compose variable depends on values outside the packaged project."""


class ComposeUnsupportedError(ValueError):
    """A Compose document uses a feature the serialized project contract excludes."""


class ComposeHealthcheck(BaseModel, extra="allow"):
    disable: bool | None = None
    test: list[str] | None = Field(default=None, min_length=1)
    interval: str | None = None
    timeout: str | None = None
    start_period: str | None = None
    start_interval: str | None = None
    retries: int | None = None


class ComposeService(BaseModel, extra="allow"):
    network_mode: str | None = None
    healthcheck: ComposeHealthcheck | None = None
    profiles: list[str] | None = None
    scale: int | None = None
    entrypoint: list[str] | None = None
    command: list[str] | None = None
    expose: list[Annotated[str, Field(coerce_numbers_to_str=True)]] = Field(default_factory=list)

    @field_validator("entrypoint", "command", mode="before")
    @classmethod
    def _split_command(cls, value: Any) -> Any:
        return shlex.split(value) if isinstance(value, str) else value


class ComposeConfig(BaseModel, extra="allow"):
    name: str | None = None
    services: dict[str, ComposeService]
    networks: dict[str, Any] = Field(default_factory=dict)

    def network_owner(self, service: str) -> str:
        """Service whose network namespace and published ports ``service`` uses."""
        if service not in self.services:
            raise ValueError(f"Compose project has no service {service!r}")
        mode = self.services[service].network_mode or ""
        if not mode.startswith("service:"):
            return service
        return self.network_owner(mode.removeprefix("service:"))

    def healthchecked_services(self) -> list[str]:
        """Services startup waits on: started by default and declaring a live healthcheck."""
        return [
            name
            for name, service in self.services.items()
            if service.healthcheck is not None
            and not service.healthcheck.disable
            and service.healthcheck.test != ["NONE"]
            and not service.profiles
            and service.scale != 0
        ]


def _interpolate_compose_value(
    value: str,
    environment: Mapping[str, str],
    *,
    escape_dollars: bool = True,
) -> str:
    result: list[str] = []
    index = 0
    while index < len(value):
        marker = value.find("$", index)
        if marker < 0:
            result.append(value[index:])
            break
        result.append(value[index:marker])
        if marker + 1 >= len(value):
            result.append("$$")
            break
        following = value[marker + 1]
        if following == "$":
            result.append("$$")
            index = marker + 2
            continue
        if following == "{":
            depth = 1
            end = marker + 2
            while end < len(value) and depth:
                if value.startswith("${", end):
                    depth += 1
                    end += 2
                    continue
                if value[end] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            if depth:
                raise ValueError("invalid Compose interpolation: unclosed variable")
            expression = value[marker + 2 : end]
            result.append(_resolve_compose_variable(expression, environment))
            index = end + 1
            continue
        match = _COMPOSE_VARIABLE.match(value, marker + 1)
        if match is None:
            result.append("$$")
            index = marker + 1
            continue
        name = match.group()
        if name not in environment:
            raise ComposeUnboundVariableError(
                f"Compose variable {name!r} is not set by the project .env"
            )
        result.append(environment[name].replace("$", "$$"))
        index = match.end()
    resolved = "".join(result)
    return resolved if escape_dollars else resolved.replace("$$", "$")


def _resolve_compose_variable(expression: str, environment: Mapping[str, str]) -> str:
    match = _COMPOSE_VARIABLE.match(expression)
    if match is None:
        raise ValueError(f"invalid Compose interpolation expression {expression!r}")
    name = match.group()
    suffix = expression[match.end() :]
    value = environment.get(name)
    escaped = value.replace("$", "$$") if value is not None else ""
    if not suffix:
        if value is None:
            raise ComposeUnboundVariableError(
                f"Compose variable {name!r} is not set by the project .env"
            )
        return escaped

    operator = next(
        (item for item in (":-", ":?", ":+", "-", "?", "+") if suffix.startswith(item)), None
    )
    if operator is None:
        raise ValueError(f"invalid Compose interpolation expression {expression!r}")
    operand = suffix[len(operator) :]
    is_set = value is not None
    is_nonempty = is_set and value != ""
    if operator == ":-":
        return escaped if is_nonempty else _interpolate_compose_value(operand, environment)
    if operator == "-":
        return escaped if is_set else _interpolate_compose_value(operand, environment)
    if operator == ":+":
        return _interpolate_compose_value(operand, environment) if is_nonempty else ""
    if operator == "+":
        return _interpolate_compose_value(operand, environment) if is_set else ""
    if (operator == ":?" and not is_nonempty) or (operator == "?" and not is_set):
        detail = operand or f"Compose variable {name!r} is required"
        raise ComposeUnboundVariableError(detail)
    return escaped


def _interpolate_compose_node(
    node: Node,
    environment: Mapping[str, str],
    seen: set[int],
) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, MappingNode):
        for _, value in node.value:
            _interpolate_compose_node(value, environment, seen)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            _interpolate_compose_node(value, environment, seen)
    elif isinstance(node, ScalarNode) and node.tag == "tag:yaml.org,2002:str":
        node.value = (
            node.value.replace("$", "$$")
            if node.style == "'"
            else _interpolate_compose_value(node.value, environment)
        )


def load_compose(path: Path, *, variables: Mapping[str, str] | None = None) -> ComposeConfig:
    """The Compose file at ``path``, its variables filled in from the project's ``.env``."""
    source = path.read_text(encoding="utf-8")
    environment: dict[str, str] = dict(variables or {})
    for key, value in dotenv_values(path.parent / ".env", interpolate=False).items():
        if value is not None and key not in environment:
            environment[key] = _interpolate_compose_value(
                value,
                environment,
                escape_dollars=False,
            )
    loader = yaml.SafeLoader(source)
    try:
        node = loader.get_single_node()
        if node is None:
            raise ValueError(f"{path.name} is not a Compose document")
        _interpolate_compose_node(node, environment, set())
        raw = loader.construct_document(node)
    finally:
        loader.dispose()
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} is not a Compose document")
    services = raw.get("services")
    if "include" in raw or (
        isinstance(services, dict)
        and any(isinstance(service, dict) and "extends" in service for service in services.values())
    ):
        raise ComposeUnsupportedError(
            "remote adaptation does not support Compose include or extends"
        )
    config = ComposeConfig.model_validate(raw)
    for name, service in raw["services"].items():
        match service.get("environment"):
            case list(entries):
                inherited = [str(entry) for entry in entries if "=" not in str(entry)]
            case dict(values):
                inherited = [key for key, value in values.items() if value is None]
            case _:
                continue
        if inherited:
            raise ComposeUnboundVariableError(
                f"Compose service {name!r} takes {', '.join(inherited)} from the host; "
                "give each a value in the Compose file"
            )
    return config


def local_compose(project: ComposeProject) -> Path:
    """The Compose file on this machine; a downloaded project has only its contents."""
    if project.contents is not None:
        raise ValueError(
            f"Compose project {project.document} was downloaded without the files it needs; "
            "run it with HostedRuntime or HUDRuntime, or load the task from its source"
        )
    return project.document.resolve()


def with_paths(config: RuntimeConfig, convert: Callable[[Path], Path]) -> RuntimeConfig:
    """``config`` with ``convert`` applied to its Compose project's paths."""
    if (project := config.compose) is None:
        return config
    paths = {"document": convert(project.document)}
    if project.root is not None:
        paths["root"] = convert(project.root)
    return config.model_copy(update={"compose": project.model_copy(update=paths)})


@dataclass(frozen=True, slots=True)
class DockerBindMount:
    source: Path
    target: PurePosixPath
    read_only: bool = True

    def __init__(
        self,
        source: str | Path,
        target: str | PurePosixPath,
        *,
        read_only: bool = True,
    ) -> None:
        resolved_source = Path(source)
        resolved_target = PurePosixPath(target)
        if not resolved_source.is_absolute():
            raise ValueError("Docker bind mount source must be absolute")
        if not resolved_target.is_absolute():
            raise ValueError("Docker bind mount target must be absolute")
        if "," in str(resolved_source) or "," in str(resolved_target):
            raise ValueError("Docker bind mount paths cannot contain commas")
        object.__setattr__(self, "source", resolved_source)
        object.__setattr__(self, "target", resolved_target)
        object.__setattr__(self, "read_only", read_only)

    def docker_argument(self) -> str:
        argument = f"type=bind,source={self.source},target={self.target}"
        return f"{argument},readonly" if self.read_only else argument


@contextlib.contextmanager
def stage(
    config: RuntimeConfig,
    published_port: str,
    *,
    seccomp: str | Path,
    service_socket: str | None = None,
    bind_mounts: Sequence[DockerBindMount] = (),
    env_vars: Mapping[str, str],
    archive: bool = False,
) -> Generator[Path]:
    """The files that launch ``config``'s project; ``archive`` adds it as ``project.tar.gz``."""
    project = cast("ComposeProject", config.compose)
    compose = local_compose(project)
    document = load_compose(compose)
    port_service = document.network_owner("main")
    mounts: list[dict[str, Any]] = [
        {"type": "volume", "source": "hud-runtime-sessions", "target": str(SESSION_STATE_ROOT)}
    ]
    mounts.extend(
        {
            "type": "bind",
            "source": str(mount.source),
            "target": str(mount.target),
            "read_only": mount.read_only,
        }
        for mount in bind_mounts
    )
    external: dict[str, dict[str, Any]] = {}
    for index, volume in enumerate(config.volumes or ()):
        source = f"hud-volume-{index}"
        external[source] = {"external": True, "name": volume.name}
        options: dict[str, Any] = {"nocopy": True}
        if volume.sub_path is not None:
            options["subpath"] = volume.sub_path
        mounts.append(
            {
                "type": "volume",
                "source": source,
                "target": volume.path,
                "read_only": True,
                "volume": options,
            }
        )
    if service_socket is not None:
        mounts.extend(
            {
                "type": "bind",
                "source": service_socket,
                "target": target,
            }
            for target in ("/var/run/docker.sock", "/media/hud/docker.sock")
        )
    main: dict[str, Any] = {
        "security_opt": [
            f"seccomp={seccomp}",
            "systempaths=unconfined",
            "apparmor=unconfined",
        ],
        "volumes": mounts,
    }
    if env_vars:
        main["environment"] = dict(env_vars)
    if (resources := config.resources) is not None:
        if resources.cpu is not None:
            main["cpus"] = resources.cpu
        if resources.memory_mb is not None:
            main["mem_limit"] = f"{resources.memory_mb}m"
        if resources.gpu is not None:
            main["gpus"] = resources.gpu.count

    with tempfile.TemporaryDirectory(prefix="hud-compose-") as directory:
        root = Path(directory)
        normalized = root / "compose.json"
        normalized.write_text(
            json.dumps(document.model_dump(mode="json", exclude_none=True)),
            encoding="utf-8",
        )
        (root / "override.json").write_text(
            json.dumps(
                {
                    "services": {"main": main},
                    "volumes": {"hud-runtime-sessions": {}, **external},
                }
            ),
            encoding="utf-8",
        )
        (root / "ports.yaml").write_text(
            f'services:\n  {port_service}:\n    ports: !override ["{published_port}"]\n',
            encoding="utf-8",
        )
        if archive:
            project_root = compose.parent if project.root is None else project.root.resolve()
            compose_path = compose.relative_to(project_root).as_posix()

            def omit_authored_compose(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                return None if info.name == compose_path else info

            with tarfile.open(root / "project.tar.gz", "w:gz") as tar:
                for entry in project_root.iterdir():
                    tar.add(entry, arcname=entry.name, filter=omit_authored_compose)
                tar.add(normalized, arcname=compose_path)
        yield root
