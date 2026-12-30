from __future__ import annotations

import asyncio
import logging
import shlex
import sys
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from hud.types.runtime import (
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    RuntimeResources,
)
from hud.utils.process import finish_output, stream_output

from .compose import SECCOMP_PROFILE, load_compose, nested_security, stage
from .resources import require_support
from .serve import serve_command

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    import modal

    from hud.types.runtime import Streams

    from .compose import ComposeConfig

logger = logging.getLogger("hud.runtimes")


class _Sandbox(Runtime):
    def __init__(
        self, sandbox_id: str, config: RuntimeConfig, tunnels: Mapping[int, modal.Tunnel]
    ) -> None:
        self.name = f"modal://{sandbox_id}"
        self.config = config
        self._tunnels = tunnels

    async def connect(self, port: int, /) -> Streams:
        host, forwarded = self._tunnels[port].tcp_socket
        return await asyncio.open_connection(host, forwarded)


class ModalRuntime:
    """Each acquisition creates a fresh Modal ``Sandbox``, terminated on exit."""

    def __init__(
        self,
        image_name: str | None = None,
        *,
        image: modal.Image | None = None,
        command: Sequence[str] | None = None,
        app: modal.App | None = None,
        app_name: str | None = None,
        workdir: str | None = None,
        runtime_config: RuntimeConfig | dict[str, Any] | None = None,
        sandbox_secrets: Sequence[modal.Secret] | None = None,
        registry_secret: modal.Secret | None = None,
    ) -> None:
        if app is not None and app_name is not None:
            raise ValueError("ModalRuntime accepts either app or app_name, not both")
        self.image_name = image_name
        self.sandbox_secrets = tuple(sandbox_secrets or ())
        self.registry_secret = registry_secret
        self.workdir = workdir
        self.command = (
            tuple(command)
            if command is not None
            else ("sh", "-c", f'PATH="$PWD/.venv/bin:$PATH" {serve_command("env.py")}')
        )
        self.app = app
        self.app_name = "hud-envs" if app_name is None else app_name
        config = None
        if runtime_config is not None:
            config = RuntimeConfig.model_validate(runtime_config)
        self.runtime_config = config
        self._image = image
        self._resolved: modal.Image | None = None
        self._image_lock = asyncio.Lock()

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        config = (self.runtime_config or RuntimeConfig()).with_overrides(config)
        if config.volumes is not None:
            raise ValueError("ModalRuntime does not support runtime_config.volumes")
        resources = config.resources or RuntimeResources()
        require_support(resources, provider="ModalRuntime", supported={"cpu", "memory_mb", "gpu"})
        gpu = resources.gpu
        gpu_type = gpu.type if gpu is not None else None
        if isinstance(gpu_type, list):
            if len(gpu_type) > 1:
                raise ValueError("ModalRuntime does not support alternative GPU types")
            gpu_type = gpu_type[0]
        project = config.compose
        if project is not None and gpu is not None:
            raise ValueError(
                "ModalRuntime cannot attach GPUs to services inside Docker-in-Docker; "
                "use a materialized image or omit runtime_config.compose"
            )
        if project is not None and self.sandbox_secrets:
            raise ValueError(
                "ModalRuntime sandbox secrets require an image runtime; attaching them to "
                "the outer Docker-in-Docker sandbox would not expose them to main"
            )
        if project is None and not (config.image or self.image_name or self._image):
            raise ValueError(
                "ModalRuntime requires image=, image_name=, runtime_config.image, "
                f"or runtime_config.compose for {name!r}"
            )
        compose = None if project is None else load_compose(project.root / project.file)
        return self._start(config, compose, gpu_type, ports, nested=nested)

    @asynccontextmanager
    async def _start(
        self,
        config: RuntimeConfig,
        compose: ComposeConfig | None,
        gpu_type: str | None,
        ports: Sequence[int],
        *,
        nested: bool,
    ) -> AsyncGenerator[Runtime]:
        import modal

        project = config.compose
        resources = config.resources or RuntimeResources()
        gpu = resources.gpu
        awaited = compose.healthchecked_services() if compose is not None else []
        if project is not None:
            image = modal.Image.from_registry("docker:28.3.3-dind")
        elif config.image is not None:
            image = (
                modal.Image.from_id(config.image.removeprefix("modal://"))
                if config.image.startswith("modal://")
                else modal.Image.from_registry(config.image, secret=self.registry_secret)
            )
        elif self.image_name is not None:
            image = modal.Image.from_name(self.image_name)
        else:
            image = self._resolved

        app = self.app
        if app is None:
            app = await modal.App.lookup.aio(self.app_name, create_if_missing=True)
        if image is None:
            image = cast("modal.Image", self._image)
            if self._resolved is None:
                async with self._image_lock:
                    if self._resolved is None:
                        await image.build.aio(app=app)
                        self._resolved = image

        sandbox_kwargs: dict[str, Any] = {}
        if project is not None:
            sandbox_kwargs["cpu"] = max(resources.cpu or 0, 4.0)
            sandbox_kwargs["memory"] = max(resources.memory_mb or 0, 8192)
        else:
            if resources.cpu is not None:
                sandbox_kwargs["cpu"] = resources.cpu
            if resources.memory_mb is not None:
                sandbox_kwargs["memory"] = resources.memory_mb
            if config.env:
                sandbox_kwargs["env"] = config.env
            if self.sandbox_secrets:
                sandbox_kwargs["secrets"] = self.sandbox_secrets
        if gpu is not None:
            gpu_type = gpu_type or "any"
            sandbox_kwargs["gpu"] = gpu_type if gpu.count == 1 else f"{gpu_type}:{gpu.count}"

        limits = config.limits or RuntimeLimits()
        run_timeout = limits.run_timeout_s or 24 * 60 * 60
        startup_timeout = limits.startup_timeout_s

        probe = modal.Probe.with_tcp(ports[0]) if ports and project is None else None
        sb = await modal.Sandbox.create.aio(
            *(self.command if project is None else ()),
            app=app,
            image=image,
            workdir=None if project is not None else self.workdir,
            unencrypted_ports=ports,
            readiness_probe=probe,
            timeout=run_timeout,
            idle_timeout=60 * 60,
            runtime="vm" if project is not None else None,
            **sandbox_kwargs,
        )
        output_tasks: tuple[asyncio.Task[None], ...] = ()
        if project is None:
            output_tasks = (
                asyncio.create_task(stream_output(sb.stdout, sys.stdout)),
                asyncio.create_task(stream_output(sb.stderr, sys.stderr)),
            )
        compose_command: str | None = None
        try:
            if probe is not None:
                await sb.wait_until_ready.aio(timeout=startup_timeout)
            if project is not None:
                compose_path = PurePosixPath("/hud/project") / project.file
                compose_command = (
                    f"docker compose --project-directory {shlex.quote(str(compose_path.parent))} "
                    f"--file {shlex.quote(str(compose_path))} "
                    "--file /hud/override.json --file /hud/ports.yaml"
                )
                with stage(
                    config,
                    published=[f"{port}:{port}" for port in ports],
                    security=nested_security("/hud/docker-seccomp.json") if nested else [],
                    service_socket=("/var/run/docker.sock" if project.service_access else None),
                    archive=True,
                ) as files:
                    for name in ("project.tar.gz", "override.json", "ports.yaml"):
                        await sb.filesystem.copy_from_local.aio(files / name, f"/hud/{name}")
                    await sb.filesystem.copy_from_local.aio(
                        SECCOMP_PROFILE, "/hud/docker-seccomp.json"
                    )
                command = (
                    "mkdir -p /hud/project && "
                    "tar -xzf /hud/project.tar.gz -C /hud/project && "
                    "until docker info >/dev/null 2>&1; do sleep 1; done && "
                    f"{compose_command} up --detach --build --remove-orphans"
                ) + (
                    f" && {compose_command} up --wait --no-deps --no-recreate --no-build "
                    f"{shlex.join(awaited)}"
                    if awaited
                    else ""
                )
                try:
                    async with asyncio.timeout(startup_timeout):
                        process = await sb.exec.aio("sh", "-c", command, timeout=startup_timeout)
                        returncode = await process.wait.aio()
                except TimeoutError:
                    raise TimeoutError(
                        f"Modal Compose startup timed out after {startup_timeout} seconds"
                    ) from None
                if returncode != 0:
                    error = (await process.stderr.read.aio()).strip()
                    raise RuntimeError(f"Modal Compose startup failed: {error}")
                logs = await sb.exec.aio(
                    "sh", "-c", f"exec {compose_command} logs --follow --no-color"
                )
                output_tasks = (
                    asyncio.create_task(stream_output(logs.stdout, sys.stdout)),
                    asyncio.create_task(stream_output(logs.stderr, sys.stderr)),
                )
            yield _Sandbox(sb.object_id, config, await sb.tunnels.aio())
        finally:
            if compose_command is not None:
                try:
                    process = await sb.exec.aio(
                        "sh",
                        "-c",
                        f"exec {compose_command} down --volumes --remove-orphans",
                        timeout=30,
                    )
                    await process.wait.aio()
                except Exception:
                    logger.warning("Modal Compose teardown failed", exc_info=True)
            try:
                await sb.terminate.aio()
            except Exception:
                logger.warning("Modal sandbox termination failed", exc_info=True)
            await finish_output(*output_tasks)
