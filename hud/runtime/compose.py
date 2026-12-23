from __future__ import annotations

import contextlib
import json
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from hud.types.compose import ComposeConfig
from hud.types.runtime import SESSION_STATE_ROOT

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from hud.types.compose import ComposeProject
    from hud.types.runtime import Volume

# Applied to every HUD environment, and default-allow on purpose: Workspace's bwrap
# sessions need the namespace and mount syscalls; unrelated kernel interfaces stay denied.
SECCOMP_PROFILE = Path(__file__).parent / "docker-seccomp.json"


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
            json.dumps(ComposeConfig.from_file(compose).model_dump(mode="json", exclude_none=True)),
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
