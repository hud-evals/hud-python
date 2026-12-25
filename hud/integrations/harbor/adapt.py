from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import to_jsonable_python

from hud.capabilities import MCP
from hud.environment.egress import ANY_HOST, BRIDGE_PORT, VISITOR_PORT, Peer
from hud.environment.task import HudTask
from hud.environment.workspace import Mount
from hud.eval.taskset import Taskset
from hud.runtimes.compose import (
    ComposeService,
    ComposeUnboundVariableError,
    ComposeUnsupportedError,
    load_compose,
)
from hud.runtimes.serve import CONTROL_PORT
from hud.types.runtime import (
    ComposeProject,
    RuntimeConfig,
    RuntimeGPU,
    RuntimeLimits,
    RuntimeResources,
    RuntimeTPU,
)
from hud.utils.naming import normalize_environment_name
from hud.version import __version__

from .config import (
    Artifact,
    Collect,
    ControllerConfig,
    EnvironmentPolicy,
    HarborCompose,
    HarborService,
    HealthcheckConfig,
    HealthcheckError,
    Network,
    PhasePolicy,
    VerifierImage,
)
from .images import (
    ImageResolutionError,
    expand_compose,
    image_environment,
    image_ports,
    require_docker,
    resolve_images,
)

LOGGER = logging.getLogger(__name__)
ASSETS = Path(__file__).parent
COMPOSE_FILENAME = "docker-compose.yaml"
CONTROLLER_ROOT = Path("/controller")
CONTROLLER_MODULE = "hud.integrations.harbor.env:env"
MOUNTS_ROOT = Path("/mounts")
TASK_ROOT = Path("/rootfs")
PROJECT = Path("compose-project")
RESERVED_PORTS = frozenset({BRIDGE_PORT, VISITOR_PORT, CONTROL_PORT})
IGNORED = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    ".git",
    ".venv",
    "venv",
    "*.egg-info",
    ".pytest_cache",
)
MCPTransport = Literal["sse", "streamable-http", "stdio"]
FindingKind = Literal["contract", "invalid"]
NetworkMode = Literal["public", "no-network", "allowlist"]


def harbor_network(mode: NetworkMode, allowed_hosts: list[str]) -> Network:
    if mode == "no-network":
        return Network(enabled=False, allowed_hosts=[])
    return Network(enabled=True, allowed_hosts=allowed_hosts if mode == "allowlist" else [ANY_HOST])


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    transport: MCPTransport
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)


class EnvironmentConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    docker_image: str | None = None
    os: Literal["linux", "windows"] = "linux"
    cpus: float | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, gt=0)
    storage_mb: int | None = Field(default=None, gt=0)
    build_timeout_sec: float | None = Field(default=None, gt=0)
    gpus: int | None = Field(default=None, ge=0)
    gpu_types: list[str] = Field(default_factory=list)
    tpu: RuntimeTPU | None = None
    network_mode: NetworkMode = "public"
    allowed_hosts: list[str] = Field(default_factory=list)
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    healthcheck: HealthcheckConfig | None = None
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)

    @property
    def runtime_resources(self) -> RuntimeResources | None:
        requested = {
            "cpu": self.cpus,
            "memory_mb": self.memory_mb,
            "storage_mb": self.storage_mb,
            "gpu": RuntimeGPU(count=self.gpus, type=self.gpu_types or None) if self.gpus else None,
            "os": None if self.os == "linux" else self.os,
            "tpu": self.tpu,
        }
        declared = {name: value for name, value in requested.items() if value is not None}
        return RuntimeResources.model_validate(declared) if declared else None

    @property
    def runtime_limits(self) -> RuntimeLimits | None:
        if self.build_timeout_sec is None:
            return None
        return RuntimeLimits(startup_timeout_s=math.ceil(self.build_timeout_sec))

    def compose_variables(self, *, main_image: str) -> dict[str, str]:
        """Return the variables Harbor defines for a task's Compose file."""
        literal_env = {name: value for name, value in self.env.items() if "$" not in value}
        infra = {
            "CONTEXT_DIR": ".",
            "MAIN_IMAGE_NAME": main_image,
            "CPUS": None if self.cpus is None else f"{self.cpus:g}",
            "MEMORY": None if self.memory_mb is None else f"{self.memory_mb}M",
            "PREBUILT_IMAGE_NAME": self.docker_image,
        }
        return literal_env | {name: value for name, value in infra.items() if value is not None}


class Phase(BaseModel):
    model_config = ConfigDict(extra="allow")

    user: str | int | None = None
    network_mode: NetworkMode | None = None
    allowed_hosts: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    timeout_sec: float | None = Field(default=None, gt=0)
    environment: EnvironmentConfig | None = None
    environment_mode: Literal["shared", "separate"] | None = None
    collect: list[Collect] = Field(default_factory=list)

    @property
    def separate(self) -> bool:
        return self.environment_mode == "separate" or self.environment is not None

    def network(self, baseline: EnvironmentConfig) -> Network:
        if self.network_mode is None:
            return harbor_network(baseline.network_mode, baseline.allowed_hosts)
        return harbor_network(self.network_mode, self.allowed_hosts)


class PackageInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str | None = None
    task: PackageInfo = Field(default_factory=PackageInfo)
    metadata: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    agent: Phase = Field(default_factory=Phase)
    verifier: Phase = Field(default_factory=Phase)
    steps: list[dict[str, Any]] | None = None


class AdaptFinding(BaseModel):
    """One independently detectable reason a Harbor task was not adapted."""

    code: str
    kind: FindingKind
    message: str


class AdaptFailure(BaseModel):
    task: str
    path: Path
    findings: tuple[AdaptFinding, ...]


@dataclass(frozen=True, slots=True)
class AdaptResult:
    taskset: Taskset
    failures: tuple[AdaptFailure, ...]


@dataclass(frozen=True, slots=True)
class HarborTask:
    path: Path
    config: TaskConfig
    instruction: str
    environment_hash: str
    compose: HarborCompose
    dockerfile: Path
    base_image: str
    resources: RuntimeResources | None


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for entry in sorted(root.rglob("*")):
        relative_path = entry.relative_to(root).as_posix().encode()
        if entry.is_symlink():
            digest.update(relative_path + b"\0symlink\0" + os.readlink(entry).encode())
        elif entry.is_file():
            digest.update(relative_path + b"\0" + entry.read_bytes())
    return digest.hexdigest()[:16]


def _relocated(compose: HarborCompose, source: Path, destination: Path) -> HarborCompose:
    document = compose.model_dump(mode="json", exclude_none=True)

    def relocate(holder: Any, key: Any) -> None:
        path = Path(holder[key])
        if not path.is_relative_to(source):
            raise ValueError(f"Compose path {holder[key]!r} is outside the task's environment")
        holder[key] = f"./{(destination / path.relative_to(source)).as_posix()}"

    for service in document["services"].values():
        if build := service.get("build"):
            relocate(build, "context")
            contexts = build.get("additional_contexts", {})
            for name, context in contexts.items():
                if not context.startswith("service:"):
                    relocate(contexts, name)
        for file in service.get("env_file", ()):
            relocate(file, "path")
        for index, _ in enumerate(service.get("label_file", ())):
            relocate(service["label_file"], index)
        for volume in service["volumes"]:
            if volume["type"] == "bind":
                relocate(volume, "source")
    for kind in ("configs", "secrets"):
        for resource in document.get(kind, {}).values():
            if "file" in resource:
                relocate(resource, "file")
    return HarborCompose.model_validate(document)


def _inspect_task(task_dir: Path) -> tuple[HarborTask | None, tuple[AdaptFinding, ...]]:
    findings: list[AdaptFinding] = []

    def add(code: str, message: str) -> None:
        kind: FindingKind = "contract" if ".unsupported." in code else "invalid"
        findings.append(AdaptFinding(code=code, kind=kind, message=message))

    try:
        raw_config = tomllib.loads((task_dir / "task.toml").read_text("utf-8"))
    except OSError as error:
        return None, (
            AdaptFinding(code="harbor.invalid.task_config_io", kind="invalid", message=str(error)),
        )
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        return None, (
            AdaptFinding(
                code="harbor.invalid.task_config_toml", kind="invalid", message=str(error)
            ),
        )

    try:
        config = TaskConfig.model_validate(raw_config)
    except ValidationError as error:
        return None, tuple(
            AdaptFinding(
                code="harbor.invalid.task_config",
                kind="invalid",
                message=f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}",
            )
            for detail in error.errors(include_url=False)
        )

    environment = config.environment
    resources = environment.runtime_resources

    if config.steps:
        add("harbor.unsupported.multi_step", "multi-step tasks are not supported")

    server_names = [server.name for server in environment.mcp_servers]
    if len(server_names) != len(set(server_names)):
        add("harbor.invalid.duplicate_mcp_name", "MCP server names must be unique")
    for name in sorted({"shell", "filetracking"} & set(server_names)):
        add(
            "harbor.invalid.reserved_mcp_name",
            f"MCP server name {name!r} is reserved by the workspace",
        )
    for server in environment.mcp_servers:
        if server.transport != "stdio" and server.url is None:
            add(
                "harbor.invalid.mcp_url",
                f"MCP server {server.name!r} requires a URL",
            )

    environment_dir = task_dir / "environment"
    environment_hash = _tree_hash(environment_dir) if environment_dir.exists() else "missing"
    built_base_image = f"hud-harbor-base:{environment_hash}"
    compose_path = environment_dir / COMPOSE_FILENAME
    compose: HarborCompose | None = None
    dockerfile = environment_dir / "Dockerfile"
    base_image: str | None = None
    if not compose_path.is_file():
        compose = HarborCompose(services={"main": HarborService()})
    else:
        try:
            authored = load_compose(
                compose_path,
                variables=environment.compose_variables(main_image=built_base_image),
            )
            main = authored.services.setdefault("main", ComposeService())
            if environment.healthcheck is None and main.healthcheck is not None:
                HealthcheckConfig.from_compose(main.healthcheck)
            compose = expand_compose(authored, environment_dir)
        except ComposeUnboundVariableError as error:
            add("harbor.unsupported.host_compose_variable", str(error))
        except ComposeUnsupportedError as error:
            add("harbor.unsupported.compose_include_extends", str(error))
        except HealthcheckError as error:
            add("harbor.invalid.healthcheck", str(error))
        except (OSError, ValueError, ImageResolutionError) as error:
            add("harbor.invalid.compose", str(error))

    if compose is not None:
        try:
            _relocated(compose, environment_dir, PROJECT / "environment")
        except ValueError as error:
            add("harbor.invalid.compose_project_path", str(error))
        compose_main = compose.services["main"]
        base_image = environment.docker_image or compose_main.image
        build = compose_main.build
        if build is not None:
            dockerfile = Path(build["context"], build.get("dockerfile", "Dockerfile")).resolve()
            if not dockerfile.is_relative_to(environment_dir.resolve()):
                add(
                    "harbor.invalid.compose_main_build_escape",
                    "Compose main build escapes environment",
                )
        if dockerfile.is_file():
            base_image = built_base_image
        elif build is not None:
            add(
                "harbor.invalid.missing_compose_main_dockerfile",
                "Compose main Dockerfile does not exist",
            )
        elif base_image is None:
            add(
                "harbor.invalid.environment_recipe",
                "main has no environment/Dockerfile, docker_image, or Compose image or build",
            )

        if not config.steps:
            if config.verifier.separate and not (task_dir / "tests" / "Dockerfile").is_file():
                add(
                    "harbor.invalid.missing_verifier_dockerfile",
                    "separate verifier requires tests/Dockerfile",
                )
            elif not (task_dir / "tests").is_dir():
                add(
                    "harbor.invalid.missing_tests",
                    "task requires a tests directory",
                )

        if {"hud-base", "hud-verifier"} & compose.services.keys():
            add(
                "harbor.invalid.reserved_compose_service",
                "Compose service names 'hud-base' and 'hud-verifier' are reserved",
            )
        for service_name, service in compose.services.items():
            if service_name == "main":
                continue
            if service.build is None and service.image is None:
                add(
                    "harbor.invalid.sidecar_recipe",
                    f"Compose service {service_name!r} has neither image nor build",
                )
        for port in sorted(compose_main.tcp_ports & RESERVED_PORTS):
            add(
                "harbor.invalid.reserved_main_port",
                f"Harbor main service port {port} conflicts with a HUD reserved port",
            )

    instruction = task_dir / "instruction.md"
    if not config.steps and not instruction.is_file():
        add(
            "harbor.invalid.missing_instruction",
            f"{task_dir.name} has no instruction.md",
        )
    if findings:
        return None, tuple(findings)

    assert compose is not None
    assert base_image is not None
    return (
        HarborTask(
            path=task_dir,
            config=config,
            instruction=instruction.read_text("utf-8"),
            environment_hash=environment_hash,
            compose=compose,
            dockerfile=dockerfile,
            base_image=base_image,
            resources=resources,
        ),
        (),
    )


def adapt(
    path: str | Path,
    *,
    hud_requirement: str = f"hud=={__version__}",
    name: str | None = None,
) -> AdaptResult:
    """Resolve Harbor images and package tasks as conventional Compose projects."""
    if name is not None and normalize_environment_name(name) != name:
        raise ValueError(f"environment name {name!r} is not a normalized environment name")
    root = Path(path).resolve()
    if (root / "task.toml").is_file():
        task_dirs = [root]
        dataset = root.parent
    elif name is not None:
        raise ValueError(f"name {name!r} applies to one Harbor task folder; {path} is not one")
    elif root.is_dir():
        task_dirs = sorted(child for child in root.iterdir() if (child / "task.toml").is_file())
        dataset = root
    else:
        task_dirs = []
        dataset = root
    if not task_dirs:
        raise ValueError(f"no Harbor tasks found in {path}")

    require_docker()
    tasks: list[HarborTask] = []
    failures: list[AdaptFailure] = []
    for task_dir in task_dirs:
        task, findings = _inspect_task(task_dir)
        if task is not None:
            tasks.append(task)
        else:
            failures.append(AdaptFailure(task=task_dir.name, path=task_dir, findings=findings))

    grouped: dict[tuple[str, str, str], list[HarborTask]] = {}
    for task in tasks:
        group_config = task.config.model_dump(
            mode="json",
            exclude={
                "task": True,
                "metadata": True,
                "steps": True,
                "artifacts": True,
                "agent": {"timeout_sec"},
                "verifier": {"timeout_sec", "collect"},
            },
        )
        config_json = json.dumps(
            group_config,
            sort_keys=True,
        )
        grouped.setdefault(
            (
                task.environment_hash,
                config_json,
                task.path.name if task.config.verifier.separate else "",
            ),
            [],
        ).append(task)

    rows = []
    base_name = normalize_environment_name(dataset.name, default="harbor")
    for group_key, group in sorted(grouped.items()):
        digest = hashlib.sha256("\0".join(group_key).encode()).hexdigest()[:12]
        environment_name = name or f"{base_name}-{digest}"
        source = group[0]
        environment = source.config.environment
        compose = source.compose
        compose_project = _relocated(compose, source.path / "environment", PROJECT / "environment")
        for service_name, service in compose_project.services.items():
            if service_name != "main" and service.build is not None and service.image is None:
                sidecar_tag = hashlib.sha256(
                    f"{source.environment_hash}\0{service_name}".encode()
                ).hexdigest()[:16]
                compose_project.services[service_name] = service.model_copy(
                    update={"image": f"hud-harbor-sidecar:{sidecar_tag}"}
                )
        compose_main = compose.services["main"].unescaped()
        workspace_mounts: list[Mount] = []
        main = compose_project.services["main"]
        runtime_volumes: list[dict[str, Any]] = []
        for index, volume in enumerate(main.volumes):
            target = PurePosixPath(volume["target"])
            if not target.is_absolute():
                raise ValueError(f"Compose main volume target must be absolute: {volume!r}")
            read_only = volume.get("read_only", False)
            runtime_volumes.append({**volume, "target": str(MOUNTS_ROOT / str(index))})
            workspace_mounts.append(
                Mount(
                    "ro" if read_only else "rw",
                    src=str(MOUNTS_ROOT / str(index)),
                    dst=compose_main.volumes[index]["target"],
                )
            )
        compose_project.services["main"] = main.model_copy(update={"volumes": runtime_volumes})
        dockerfile = source.dockerfile
        base_image = source.base_image

        separate = source.config.verifier.separate
        verifier_environment = source.config.verifier.environment or EnvironmentConfig()
        verifier_image = base_image
        if separate:
            verifier_dockerfile = source.path / "tests" / "Dockerfile"
            verifier_image = (
                f"hud-harbor-verifier:{environment_name}-{_tree_hash(verifier_dockerfile.parent)}"
            )

        peers: list[Peer] = []
        peer_services: set[str] = set()
        completed_services: set[str] = set()
        for service in compose.services.values():
            completed_services.update(
                name
                for name, dependency in service.depends_on.items()
                if dependency["condition"] == "service_completed_successfully"
            )
        for service_name, service in compose.services.items():
            if service_name == "main" or service_name in completed_services:
                continue
            if service.tcp_ports:
                peers.extend(
                    Peer(service_name, port, target=(service_name, port))
                    for port in sorted(service.tcp_ports)
                )
            else:
                peer_services.add(service_name)
        try:
            resolved = resolve_images(
                source,
                compose_project,
                verifier_image=verifier_image,
                peer_services=peer_services,
            )
        except ImageResolutionError as error:
            finding = AdaptFinding(code="harbor.invalid.image", kind="invalid", message=str(error))
            failures.extend(
                AdaptFailure(task=task.path.name, path=task.path, findings=(finding,))
                for task in group
            )
            continue
        for service_name, image_config in sorted(resolved.peers.items()):
            service_ports = image_ports(image_config, image=f"Compose service {service_name!r}")
            peers.extend(
                Peer(service_name, port, target=(service_name, port))
                for port in sorted(service_ports)
            )
        context = dataset / ".hud-adapt" / environment_name
        if context.exists():
            shutil.rmtree(context)
        project = context / PROJECT
        payload = project / "main"
        (payload / "packages").mkdir(parents=True)
        shutil.copy2(ASSETS / "install.sh", payload / "install.sh")
        shutil.copy2(ASSETS / "Dockerfile", payload / "Dockerfile")
        (context / "env.py").write_text(
            f'"""Deploy identity for this project; the image serves {CONTROLLER_MODULE}."""\n\n'
            "from hud import Environment\n\n"
            f"env = Environment({environment_name!r})\n",
            encoding="utf-8",
            newline="\n",
        )

        workdir = environment.workdir or compose_main.working_dir or resolved.main.get("WorkingDir")
        if workdir is not None and not isinstance(workdir, str):
            raise ValueError("OCI image WorkingDir must be a string")
        workdir = workdir or "/"
        image_user = compose_main.user
        if image_user is None:
            image_user = resolved.main.get("User") or None
        if image_user is not None and not isinstance(image_user, (str, int)):
            raise ValueError("OCI image User must be a string")
        entrypoint = compose_main.entrypoint
        if entrypoint is None:
            entrypoint = resolved.main.get("Entrypoint") or []
        if not isinstance(entrypoint, list) or not all(
            isinstance(argument, str) for argument in entrypoint
        ):
            raise ValueError("OCI image Entrypoint must be a list of strings")
        ports = compose_main.tcp_ports | (
            image_ports(resolved.main, image="main image") - RESERVED_PORTS
        )
        verifier_image_user = (resolved.verifier.get("User") or None) if separate else image_user
        verifier_workdir = (
            verifier_environment.workdir or resolved.verifier.get("WorkingDir") or "/"
        )
        if not isinstance(verifier_workdir, str):
            raise ValueError("OCI verifier image WorkingDir must be a string")
        healthcheck = environment.healthcheck
        if healthcheck is None and compose_main.healthcheck is not None:
            healthcheck = HealthcheckConfig.from_compose(compose_main.healthcheck)
        agent_phase = source.config.agent
        verifier_phase = source.config.verifier
        controller_config = ControllerConfig(
            name=environment_name,
            mounts=workspace_mounts,
            workdir=workdir,
            image_user=image_user,
            image_env=image_environment(resolved.main),
            entrypoint=entrypoint,
            ports=sorted(ports),
            verifier_root="/verifier" if separate else None,
            verifier_image=VerifierImage(
                workdir=verifier_workdir,
                env=image_environment(resolved.verifier),
            ),
            environment=EnvironmentPolicy(
                env={**compose_main.environment, **environment.env},
                network=harbor_network(environment.network_mode, environment.allowed_hosts),
                healthcheck=healthcheck,
            ),
            agent=PhasePolicy(
                user=image_user if agent_phase.user is None else agent_phase.user,
                network=agent_phase.network(environment),
                env=agent_phase.env,
            ),
            verifier=PhasePolicy(
                user=verifier_image_user if verifier_phase.user is None else verifier_phase.user,
                network=verifier_phase.network(verifier_phase.environment or environment),
                env=(
                    verifier_phase.env
                    if verifier_phase.environment is None
                    else {**verifier_phase.environment.env, **verifier_phase.env}
                ),
            ),
            capabilities=to_jsonable_python(
                [
                    MCP(
                        name=server.name,
                        url=cast("str", server.url),
                        transport=server.transport,
                    )
                    for server in environment.mcp_servers
                    if server.transport != "stdio"
                ]
            ),
            local_aliases=["main"],
            peers=peers,
        )
        (payload / "config.json").write_text(
            json.dumps(controller_config.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        wheel = Path(hud_requirement)
        requirement = hud_requirement
        if wheel.suffix == ".whl" and wheel.is_file():
            shutil.copy2(wheel, payload / "packages" / wheel.name)
            requirement = f"{CONTROLLER_ROOT}/packages/{wheel.name}"

        tag = hashlib.sha256(f"{_tree_hash(payload)}\0{requirement}".encode()).hexdigest()[:16]
        image = f"hud-harbor:{environment_name}-{tag}"
        group_service_access = any(
            item.service != "main"
            for task in group
            for item in (*task.config.verifier.collect, *task.config.artifacts)
        )
        runtime_command = [
            "/controller/venv/bin/hud",
            "serve",
            CONTROLLER_MODULE,
            "--host",
            "0.0.0.0",  # noqa: S104 - container control channel
            "--port",
            str(CONTROL_PORT),
        ]
        for service_name, service in compose_project.services.items():
            main_dependency = service.depends_on.get("main")
            if (
                service_name != "main"
                and main_dependency is not None
                and main_dependency["condition"] == "service_healthy"
            ):
                main_dependency["condition"] = "service_started"
        source_environment = source.path / "environment"
        project_environment = project / "environment"
        if source_environment.is_dir():
            shutil.copytree(source_environment, project_environment, symlinks=True)
        else:
            project_environment.mkdir()
        authored_main = compose_project.services["main"]
        base_build = authored_main.build
        if base_build is None and dockerfile.is_file():
            base_build = {"context": f"./{PROJECT}/environment"}
        additional_contexts: dict[str, str] = {}
        if base_build is not None:
            # scale: 0 keeps build-only services in the Compose model so
            # service: additional contexts resolve, without starting them.
            compose_project.services["hud-base"] = HarborService(
                image=base_image,
                build=base_build,
                scale=0,
            )
            additional_contexts["hud-base"] = "service:hud-base"
        if separate:
            shutil.copytree(source.path / "tests", project / "verifier", symlinks=True)
            compose_project.services["hud-verifier"] = HarborService(
                image=verifier_image,
                build={"context": f"./{PROJECT}/verifier"},
                scale=0,
            )
            additional_contexts["hud-verifier"] = "service:hud-verifier"

        wrapper_build: dict[str, Any] = {
            "context": f"./{PROJECT}/main",
            "target": (
                "verifier" if separate else "service-access" if group_service_access else "plain"
            ),
            "args": {
                "BASE_IMAGE": "hud-base" if base_build is not None else base_image,
                "VERIFIER_IMAGE": "hud-verifier" if separate else base_image,
                "HUD_REQUIREMENT": requirement,
            },
        }
        if additional_contexts:
            wrapper_build["additional_contexts"] = additional_contexts
        compose_project.services["main"] = authored_main.model_copy(
            update={
                "image": image,
                "build": wrapper_build,
                "entrypoint": [],
                "command": runtime_command,
                "working_dir": None,
                "user": None,
                "healthcheck": None,
            }
        )

        if not separate:
            tests_root = project / "tests"
            tests_root.mkdir()
            for task in group:
                shutil.copytree(
                    task.path / "tests",
                    tests_root / task.path.name,
                    symlinks=True,
                    ignore=IGNORED,
                )
            main = compose_project.services["main"]
            compose_project.services["main"] = main.model_copy(
                update={
                    "volumes": [
                        *main.volumes,
                        {
                            "type": "bind",
                            "source": f"./{PROJECT}/tests",
                            "target": f"{CONTROLLER_ROOT}/tests",
                            "read_only": True,
                        },
                    ]
                }
            )
        compose_document = context / "compose.yaml"
        compose_document.write_text(
            json.dumps(
                compose_project.model_dump(mode="json", exclude_none=True),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        group_rows = []
        for task in group:
            config = task.config
            task_separate = config.verifier.separate
            task_config = {
                "id": task.path.name,
                "description": config.task.description,
                "verifier_timeout": config.verifier.timeout_sec or 600.0,
                "separate_verifier": task_separate,
                "collect": [hook.model_dump() for hook in config.verifier.collect],
                "artifacts": [
                    artifact.model_dump(
                        exclude_none=True,
                        exclude={"exclude"} if not artifact.exclude else None,
                    )
                    for artifact in config.artifacts
                ],
            }
            verifier_environment = config.verifier.environment
            verifier_resources = (
                verifier_environment.runtime_resources if verifier_environment else None
            )
            verifier_limits = verifier_environment.runtime_limits if verifier_environment else None
            needs_service_access = any(
                item.service != "main" for item in (*config.verifier.collect, *config.artifacts)
            )
            runtime_limits = config.environment.runtime_limits
            verifier_uses_actor = (
                verifier_resources == task.resources and verifier_limits == runtime_limits
            )
            metadata = dict(config.metadata)
            if config.task.keywords:
                metadata.setdefault("keywords", config.task.keywords)
            row = HudTask(
                env=environment_name,
                id="run",
                args={
                    "instruction": task.instruction,
                    "task": task_config,
                },
                slug=task.path.name,
                timeout=config.agent.timeout_sec,
                metadata=metadata,
                runtime_config=RuntimeConfig(
                    compose=ComposeProject(
                        document=compose_document,
                        root=context,
                        service_access=(True if needs_service_access else None),
                    ),
                    resources=task.resources,
                    limits=runtime_limits,
                ),
                verifier=(
                    HudTask(
                        env=environment_name,
                        id="verify",
                        args={"task": task_config},
                        slug=f"{task.path.name}:verify",
                        runtime_config=(
                            RuntimeConfig(
                                compose=ComposeProject(
                                    document=compose_document,
                                    root=context,
                                ),
                                resources=verifier_resources,
                                limits=verifier_limits,
                            )
                            if not verifier_uses_actor
                            and (verifier_resources is not None or verifier_limits is not None)
                            else None
                        ),
                    )
                    if task_separate
                    else None
                ),
            )
            rows.append(row)
            group_rows.append(row)
        Taskset(dataset.name, group_rows).to_file(context / "tasks.json")

    LOGGER.info("adapted %d Harbor project(s)", len({task.env for task in rows}))
    return AdaptResult(
        taskset=Taskset(dataset.name, rows),
        failures=tuple(failures),
    )
