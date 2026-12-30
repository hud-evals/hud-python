from __future__ import annotations

import asyncio
import json
import sys
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from hud.types.runtime import (
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    RuntimeResources,
)
from hud.utils.process import create_process_group_exec, finish_output, stream_output

from .compose import SECCOMP_PROFILE, load_compose, nested_security, stage
from .resources import require_support

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import ComposeProject, Streams

    from .compose import ComposeConfig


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
    command = " ".join(["docker", *(arg for arg in args if not arg.startswith("--env="))])
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
    except TimeoutError:
        await group.terminate()
        raise RuntimeError(f"{command} timed out after {timeout_s:.0f}s") from None
    except asyncio.CancelledError:
        await group.terminate()
        raise
    if check and process.returncode != 0:
        detail = err.decode("utf-8", "replace").strip() or out.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{command} failed ({process.returncode}): {detail}")
    return out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


@asynccontextmanager
async def _docker_deadline(
    seconds: float | None,
    teardown: Sequence[str],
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


class _Container(Runtime):
    def __init__(self, container: str, config: RuntimeConfig, *, publisher: str) -> None:
        self.name = f"docker://{container[:12]}"
        self.config = config
        self._containers = (container, publisher)
        self._published: dict[int, int] = {}

    async def connect(self, port: int, /) -> Streams:
        if port not in self._published:
            publisher = await self._running_publisher()
            published = publisher["NetworkSettings"]["Ports"].get(f"{port}/tcp")
            if not published:
                raise ConnectionRefusedError(f"{self.name} does not publish port {port} yet")
            self._published[port] = int(published[0]["HostPort"])
        try:
            return await asyncio.open_connection("127.0.0.1", self._published[port])
        except OSError:
            self._published.pop(port, None)
            raise

    async def require_free_disk(self, storage_mb: int) -> None:
        container, _ = self._containers
        output, _ = await _docker("exec", container, "df", "-Pk", "/", check=False)
        try:
            available_kib = int(output.strip().splitlines()[-1].split()[-3])
        except (IndexError, ValueError):
            await self._running_publisher()
            raise RuntimeError(f"{self.name}: could not measure its free disk") from None
        available_mb = available_kib // 1024
        if available_mb < storage_mb:
            raise RuntimeError(
                f"DockerRuntime requires {storage_mb} MB of free disk; "
                f"the environment has {available_mb} MB"
            )

    async def _running_publisher(self) -> dict[str, Any]:
        inspected, _ = await _docker("inspect", *self._containers)
        main, publisher = json.loads(inspected)
        for container in (main, publisher):
            if not container["State"]["Running"]:
                out, err = await _docker("logs", "--tail", "40", container["Id"])
                code = container["State"]["ExitCode"]
                raise RuntimeError(f"{self.name} exited with code {code}:\n{(out + err).strip()}")
        return publisher


@asynccontextmanager
async def _held(
    machine: _Container, *, logs: Sequence[str], teardown: Sequence[str]
) -> AsyncGenerator[Runtime]:
    resources = machine.config.resources or RuntimeResources()
    limits = machine.config.limits or RuntimeLimits()
    async with _docker_output(*logs):
        if resources.storage_mb is not None:
            await machine.require_free_disk(resources.storage_mb)
        async with _docker_deadline(limits.run_timeout_s, teardown):
            yield machine


class DockerRuntime:
    """Makes each runtime a container, or a Compose project, on the local Docker."""

    def __init__(
        self,
        image: str | None = None,
        *,
        runtime_config: RuntimeConfig | dict[str, Any] | None = None,
    ) -> None:
        config = RuntimeConfig(image=image) if image is not None else RuntimeConfig()
        if runtime_config is not None:
            config = config.with_overrides(RuntimeConfig.model_validate(runtime_config))
        self.runtime_config = config

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        config = self.runtime_config.with_overrides(config)
        resources = config.resources or RuntimeResources()
        require_support(
            resources,
            provider="DockerRuntime",
            supported={"cpu", "memory_mb", "storage_mb", "gpu"},
        )
        if resources.gpu is not None and resources.gpu.type is not None:
            raise ValueError("DockerRuntime cannot select GPUs by type")
        published = [f"127.0.0.1::{port}" for port in ports]
        security = nested_security(SECCOMP_PROFILE) if nested else []
        project = config.compose
        if project is not None:
            document = load_compose(project.root / project.file)
            return self._compose(config, project, document, published, security)
        if config.image is None:
            raise ValueError(
                "DockerRuntime requires runtime_config.image or runtime_config.compose "
                f"for {name!r}"
            )
        return self._container(config, config.image, published, security)

    @asynccontextmanager
    async def _compose(
        self,
        config: RuntimeConfig,
        project: ComposeProject,
        document: ComposeConfig,
        published: list[str],
        security: list[str],
    ) -> AsyncGenerator[Runtime]:
        startup_timeout = (config.limits or RuntimeLimits()).startup_timeout_s
        service_socket = None
        if project.service_access:
            endpoint, _ = await _docker(
                "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
            )
            parsed = urlsplit(endpoint.strip())
            if parsed.scheme != "unix" or not parsed.path:
                raise ValueError(
                    "DockerRuntime gives a Compose project service access only when Docker "
                    f"listens on a unix socket, not {endpoint.strip()}"
                )
            service_socket = parsed.path
        with stage(
            config, published=published, security=security, service_socket=service_socket
        ) as files:
            command = (
                "compose",
                "--project-name",
                f"hud-{uuid.uuid4().hex[:12]}",
                "--project-directory",
                str((project.root / project.file).parent),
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
                if awaited := document.healthchecked_services():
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
                main, publisher = [
                    (await _docker(*command, "ps", "--all", "--quiet", service))[0].strip()
                    for service in ("main", document.network_owner("main"))
                ]
                async with _held(
                    _Container(main, config, publisher=publisher),
                    logs=(*command, "logs", "--follow", "--no-color"),
                    teardown=teardown,
                ) as machine:
                    yield machine
            finally:
                await _docker(*teardown, check=False)

    @asynccontextmanager
    async def _container(
        self,
        config: RuntimeConfig,
        image: str,
        published: list[str],
        security: list[str],
    ) -> AsyncGenerator[Runtime]:
        resources = config.resources or RuntimeResources()
        startup_timeout = (config.limits or RuntimeLimits()).startup_timeout_s

        options = [f"--publish={address}" for address in published]
        options += [f"--security-opt={option}" for option in security]
        options += [f"--env={key}={value}" for key, value in (config.env or {}).items()]
        if resources.cpu is not None:
            options.append(f"--cpus={resources.cpu}")
        if resources.memory_mb is not None:
            options.append(f"--memory={resources.memory_mb}m")
        if resources.gpu is not None:
            options.append(f"--gpus={resources.gpu.count}")
        for volume in config.volumes or ():
            mount = f"type=volume,source={volume.name},target={volume.path},readonly,volume-nocopy"
            if volume.sub_path is not None:
                mount += f",volume-subpath={volume.sub_path}"
            options.append(f"--mount={mount}")
        if config.volumes is not None:
            await _docker(
                "volume",
                "inspect",
                *sorted({volume.name for volume in config.volumes}),
                timeout_s=startup_timeout,
            )
        found, _ = await _docker("image", "inspect", "--format={{.Id}}", image, check=False)
        if not found.strip():
            await _docker("pull", image)
        name = f"hud-{uuid.uuid4().hex[:12]}"
        creating = asyncio.create_task(_docker("create", f"--name={name}", *options, image))
        try:
            out, _ = await asyncio.shield(creating)
            container = out.strip()
            await _docker("start", container, timeout_s=startup_timeout)
            async with _held(
                _Container(container, config, publisher=container),
                logs=("logs", "--follow", container),
                teardown=("rm", "--force", container),
            ) as machine:
                yield machine
        finally:
            await asyncio.wait([creating])
            await _docker("rm", "--force", name, check=False)
