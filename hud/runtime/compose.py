from __future__ import annotations

import contextlib
import json
import re
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml
from dotenv import dotenv_values
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from hud.types.runtime import SESSION_STATE_ROOT, ComposeConfig, ComposeProjectRef

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from hud.types.runtime import ComposeProject, RuntimeConfig, Volume

# Applied to every HUD environment, and default-allow on purpose: Workspace's bwrap
# sessions need the namespace and mount syscalls; unrelated kernel interfaces stay denied.
SECCOMP_PROFILE = Path(__file__).parent / "docker-seccomp.json"

_COMPOSE_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ComposeUnboundVariableError(ValueError):
    """A Compose variable depends on values outside the packaged project."""


class ComposeUnsupportedError(ValueError):
    """A Compose document uses a feature the serialized project contract excludes."""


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
    return ComposeConfig.model_validate(raw)


def inline_compose(config: RuntimeConfig) -> RuntimeConfig:
    """``config`` with its Compose file's contents in place of the local path."""
    project = config.compose
    if project is None or not isinstance(project.document, Path):
        return config
    path = project.document.resolve()
    changes: dict[str, ComposeConfig | ComposeProjectRef] = {"document": load_compose(path)}
    if isinstance(project.root, Path):
        relative = path.relative_to(project.root.resolve()).as_posix()
        changes["root"] = ComposeProjectRef(compose_path=relative)
    return config.model_copy(update={"compose": project.model_copy(update=changes)})


@dataclass(frozen=True, slots=True)
class ComposeLaunchFiles:
    compose: Path
    project_directory: Path
    override: Path
    ports: Path
    archive: Path | None


@dataclass(frozen=True, slots=True)
class DockerBindMount:
    source: Path
    target: PurePosixPath
    read_only: bool = True

    def __init__(
        self,
        source: str | Path,
        target: str | PurePosixPath,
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

    def compose_volume(self) -> dict[str, str | bool]:
        volume: dict[str, str | bool] = {
            "type": "bind",
            "source": str(self.source),
            "target": str(self.target),
        }
        if self.read_only:
            volume["read_only"] = True
        return volume


@contextlib.contextmanager
def stage(
    project: ComposeProject,
    published_port: str,
    *,
    port_service: str = "main",
    seccomp: str | Path,
    service_socket: str | None = None,
    bind_mounts: Sequence[DockerBindMount] = (),
    volumes: Sequence[Volume] = (),
    env_vars: Mapping[str, str] | None = None,
    cpu: float | None = None,
    memory_mb: int | None = None,
    gpu_count: int | None = None,
    archive: bool = False,
) -> Generator[ComposeLaunchFiles]:
    if not isinstance(project.document, Path):
        raise ValueError("Compose project is not available on the local filesystem")
    compose = project.document.resolve()
    mounts: list[dict[str, Any]] = [
        {"type": "volume", "source": "hud-runtime-sessions", "target": str(SESSION_STATE_ROOT)}
    ]
    mounts.extend(mount.compose_volume() for mount in bind_mounts)
    external: dict[str, dict[str, Any]] = {}
    for index, volume in enumerate(volumes):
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
    if cpu is not None:
        main["cpus"] = cpu
    if memory_mb is not None:
        main["mem_limit"] = f"{memory_mb}m"
    if gpu_count is not None:
        main["gpus"] = gpu_count

    with tempfile.TemporaryDirectory(prefix="hud-compose-") as directory:
        root = Path(directory)
        normalized = root / "compose.json"
        normalized.write_text(
            json.dumps(load_compose(compose).model_dump(mode="json", exclude_none=True)),
            encoding="utf-8",
        )
        override = root / "override.json"
        override.write_text(
            json.dumps(
                {
                    "services": {"main": main},
                    "volumes": {"hud-runtime-sessions": {}, **external},
                }
            ),
            encoding="utf-8",
        )
        ports = root / "ports.yaml"
        ports.write_text(
            f'services:\n  {port_service}:\n    ports: !override ["{published_port}"]\n',
            encoding="utf-8",
        )
        archive_path = None
        if archive:
            archive_path = root / "project.tar.gz"
            project_root = (
                project.root.resolve() if isinstance(project.root, Path) else compose.parent
            )
            compose_path = compose.relative_to(project_root).as_posix()

            def omit_authored_compose(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                return None if info.name == compose_path else info

            with tarfile.open(archive_path, "w:gz") as tar:
                for entry in project_root.iterdir():
                    tar.add(entry, arcname=entry.name, filter=omit_authored_compose)
                tar.add(normalized, arcname=compose_path)
        yield ComposeLaunchFiles(
            compose=normalized,
            project_directory=compose.parent,
            override=override,
            ports=ports,
            archive=archive_path,
        )
