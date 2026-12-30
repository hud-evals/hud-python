from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from hud.types.runtime import (
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    RuntimeResources,
)
from hud.utils.process import create_process_group_exec, finish_output, stream_output

from .compose import (
    SECCOMP_PROFILE,
    DockerBindMount,
    load_compose,
    stage,
)
from .resources import require_support
from .serve import CONTROL_PORT, PORT_ANNOUNCEMENT

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import ComposeProject

    from .compose import ComposeConfig

logger = logging.getLogger("hud.runtimes")

_DOCKER_SECURITY_ARGS = (
    "--security-opt",
    f"seccomp={SECCOMP_PROFILE}",
    "--security-opt",
    "systempaths=unconfined",
    "--security-opt",
    "apparmor=unconfined",
)


async def _docker(
    *args: str, check: bool = True, timeout_s: float | None = None
) -> tuple[str, str]:
    group = await create_process_group_exec(
        "docker",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    process = group.process
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
    except TimeoutError:
        await group.terminate()
        raise RuntimeError(f"docker {' '.join(args)} timed out after {timeout_s:.0f}s") from None
    except asyncio.CancelledError:
        await group.terminate()
        raise
    if check and process.returncode != 0:
        detail = err.decode("utf-8", "replace").strip() or out.decode("utf-8", "replace").strip()
        raise RuntimeError(f"docker {' '.join(args)} failed ({process.returncode}): {detail}")
    return out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


async def _require_free_disk(exec_in_main: Sequence[str], storage_mb: int) -> None:
    output, _ = await _docker(*exec_in_main, "df", "-Pk", "/")
    try:
        available_kib = int(output.strip().splitlines()[-1].split()[-3])
    except (IndexError, ValueError):
        raise RuntimeError("DockerRuntime could not measure the environment's free disk") from None
    available_mb = available_kib // 1024
    if available_mb < storage_mb:
        raise RuntimeError(
            f"DockerRuntime requires {storage_mb} MB of free disk; "
            f"the environment has {available_mb} MB"
        )


async def _published_port(docker: Sequence[str], owner: str, port: int, name: str) -> int:
    mapping, _ = await _docker(*docker, "port", owner, str(port))
    if not mapping.strip():
        logs_out, logs_err = await _docker(*docker, "logs", "--tail", "40", owner, check=False)
        raise RuntimeError(
            f"{name} exited before serving port {port}:\n{(logs_err or logs_out).strip()}"
        )
    return int(mapping.strip().splitlines()[0].rsplit(":", 1)[1])


@asynccontextmanager
async def _docker_deadline(
    seconds: float | None,
    teardown: tuple[str, ...],
) -> AsyncGenerator[None]:
    if seconds is None:
        yield
        return

    async def expire() -> None:
        await asyncio.sleep(seconds)
        await _docker(*teardown, check=False)

    expiry = asyncio.create_task(expire())
    try:
        yield
    finally:
        expiry.cancel()
        await asyncio.gather(expiry, return_exceptions=True)


async def _wait_serving(container: str, name: str, seconds: float) -> None:
    logs = await create_process_group_exec(
        "docker",
        "logs",
        "--follow",
        container,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    logs_stdout = cast("asyncio.StreamReader", logs.stdout)
    tail: deque[str] = deque(maxlen=40)
    try:
        async with asyncio.timeout(seconds):
            while True:
                try:
                    line = await logs_stdout.readline()
                except ValueError:
                    continue
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                if text.startswith(PORT_ANNOUNCEMENT):
                    return
                tail.append(text)
            code, _ = await _docker("wait", container)
    except TimeoutError:
        raise TimeoutError(f"{name} did not serve within {seconds:.0f}s") from None
    finally:
        await logs.terminate()
    output = "\n".join(tail).strip() or "(no output)"
    raise RuntimeError(f"{name} exited with code {code.strip()} before serving:\n{output}")


@asynccontextmanager
async def _docker_output(*args: str) -> AsyncGenerator[None]:
    process = await create_process_group_exec(
        "docker",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout = cast("asyncio.StreamReader", process.stdout)
    stderr = cast("asyncio.StreamReader", process.stderr)
    tasks = (
        asyncio.create_task(stream_output(stdout, sys.stdout)),
        asyncio.create_task(stream_output(stderr, sys.stderr)),
    )
    try:
        yield
    finally:
        await process.terminate()
        await finish_output(*tasks)


class DockerRuntime:
    def __init__(
        self,
        image: str | None = None,
        *,
        port: int = CONTROL_PORT,
        run_args: Sequence[str] = (),
        bind_mounts: Sequence[DockerBindMount] = (),
        compose_service_socket: str | Path | None = None,
        runtime_config: RuntimeConfig | dict[str, Any] | None = None,
        env_vars: Mapping[str, str] | None = None,
    ) -> None:
        self.port = port
        self.run_args = tuple(run_args)
        self.bind_mounts = tuple(bind_mounts)
        self.env_vars = dict(env_vars or {})
        self.compose_service_socket = (
            str(Path(compose_service_socket)) if compose_service_socket is not None else None
        )
        config = RuntimeConfig(image=image) if image is not None else RuntimeConfig()
        if runtime_config is not None:
            config = config.with_overrides(RuntimeConfig.model_validate(runtime_config))
        self.runtime_config = config if config != RuntimeConfig() else None

    def __call__(
        self, name: str, config: RuntimeConfig | None, /
    ) -> AbstractAsyncContextManager[Runtime]:
        config = (self.runtime_config or RuntimeConfig()).with_overrides(config)
        resources = config.resources or RuntimeResources()
        require_support(
            resources,
            provider="DockerRuntime",
            supported={"cpu", "memory_mb", "storage_mb", "gpu"},
        )
        if resources.gpu is not None and resources.gpu.type is not None:
            raise ValueError("DockerRuntime cannot select GPUs by type")
        project = config.compose
        if project is not None:
            if self.run_args:
                raise ValueError("DockerRuntime run_args apply only to image environments")
            return self._compose(config, project, load_compose(project.root / project.file))
        if config.image is None:
            raise ValueError(
                "DockerRuntime requires runtime_config.image or runtime_config.compose "
                f"for {name!r}"
            )
        return self._container(config, config.image)

    @asynccontextmanager
    async def _compose(
        self, config: RuntimeConfig, compose_project: ComposeProject, compose_config: ComposeConfig
    ) -> AsyncGenerator[DockerEndpoint]:
        resources = config.resources or RuntimeResources()
        limits = config.limits or RuntimeLimits()
        startup_timeout, run_timeout = limits.startup_timeout_s, limits.run_timeout_s
        compose = compose_project.root / compose_project.file
        port_service = compose_config.network_owner("main")
        service_socket = None
        if compose_project.service_access:
            service_socket = self.compose_service_socket
            if service_socket is None:
                endpoint, _ = await _docker(
                    "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
                )
                parsed = urlsplit(endpoint.strip())
                if parsed.scheme != "unix" or not parsed.path:
                    raise ValueError(
                        "DockerRuntime Compose service access through a remote daemon "
                        "requires compose_service_socket"
                    )
                service_socket = parsed.path
        project = f"hud-{uuid.uuid4().hex[:12]}"
        with stage(
            config,
            f"127.0.0.1::{self.port}",
            seccomp=SECCOMP_PROFILE,
            service_socket=service_socket,
            bind_mounts=self.bind_mounts,
            env_vars=self.env_vars,
        ) as files:
            command = (
                "compose",
                "--project-name",
                project,
                "--project-directory",
                str(compose.parent),
                "--file",
                str(files / "compose.json"),
                "--file",
                str(files / "override.json"),
                "--file",
                str(files / "ports.yaml"),
            )
            teardown = (*command, "down", "--volumes", "--remove-orphans")
            loop = asyncio.get_running_loop()
            try:
                await _docker(*command, "create", "--build", "--remove-orphans")
                startup_deadline = loop.time() + startup_timeout
                await _docker(
                    *command,
                    "up",
                    "--detach",
                    "--no-build",
                    "--no-recreate",
                    timeout_s=startup_timeout,
                )
                if awaited := compose_config.healthchecked_services():
                    await _docker(
                        *command,
                        "up",
                        "--wait",
                        "--no-deps",
                        "--no-recreate",
                        "--no-build",
                        *awaited,
                        timeout_s=startup_deadline - loop.time(),
                    )
                out, _ = await _docker(*command, "ps", "--all", "--quiet", "main")
                container = out.strip()
                async with _docker_output(*command, "logs", "--follow", "--no-color"):
                    await _wait_serving(
                        container,
                        "Compose main service",
                        startup_deadline - loop.time(),
                    )
                    if resources.storage_mb is not None:
                        await _require_free_disk(
                            (*command, "exec", "-T", "main"), resources.storage_mb
                        )
                    host_port = await _published_port(
                        command, port_service, self.port, f"Compose {port_service} service"
                    )
                    async with _docker_deadline(run_timeout, teardown):
                        yield DockerEndpoint(
                            f"tcp://127.0.0.1:{host_port}",
                            config=config,
                            container=container,
                        )
            finally:
                await _docker(*teardown, check=False)

    @asynccontextmanager
    async def _container(self, config: RuntimeConfig, image: str) -> AsyncGenerator[DockerEndpoint]:
        resources = config.resources or RuntimeResources()
        limits = config.limits or RuntimeLimits()
        startup_timeout, run_timeout = limits.startup_timeout_s, limits.run_timeout_s

        resource_args: list[str] = []
        if resources.cpu is not None:
            resource_args.extend(("--cpus", str(resources.cpu)))
        if resources.memory_mb is not None:
            resource_args.extend(("--memory", f"{resources.memory_mb}m"))
        if resources.gpu is not None:
            resource_args.extend(("--gpus", str(resources.gpu.count)))

        env_args: list[str] = []
        for key, value in self.env_vars.items():
            env_args.extend(("--env", f"{key}={value}"))
        mount_args: list[str] = []
        for mount in self.bind_mounts:
            mount_args.extend(("--mount", mount.docker_argument()))
        for volume in config.volumes or ():
            argument = (
                f"type=volume,source={volume.name},target={volume.path},readonly,volume-nocopy"
            )
            if volume.sub_path is not None:
                argument += f",volume-subpath={volume.sub_path}"
            mount_args.extend(("--mount", argument))
        container = ""
        try:
            if config.volumes is not None:
                await _docker(
                    "volume",
                    "inspect",
                    *sorted({volume.name for volume in config.volumes}),
                    timeout_s=startup_timeout,
                )
            out, _ = await _docker(
                "create",
                *self.run_args,
                *env_args,
                *resource_args,
                *mount_args,
                *_DOCKER_SECURITY_ARGS,
                "--publish",
                f"127.0.0.1::{self.port}",
                image,
            )
            container = out.strip()
            await _docker("start", container, timeout_s=startup_timeout)
            teardown = ("rm", "--force", container)
            async with _docker_output("logs", "--follow", container):
                await _wait_serving(
                    container,
                    f"container for image {image!r}",
                    startup_timeout,
                )
                if resources.storage_mb is not None:
                    await _require_free_disk(("exec", container), resources.storage_mb)
                host_port = await _published_port(
                    (), container, self.port, f"container for image {image!r}"
                )
                async with _docker_deadline(run_timeout, teardown):
                    yield DockerEndpoint(
                        f"tcp://127.0.0.1:{host_port}",
                        config=config,
                        container=container,
                    )
        finally:
            if container:
                await _docker("rm", "--force", container, check=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockerEndpoint(Runtime):
    container: str
