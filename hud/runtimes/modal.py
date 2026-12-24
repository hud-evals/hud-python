from __future__ import annotations

import asyncio
import logging
import math
import shlex
import sys
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar

from hud.types.runtime import (
    READY_TIMEOUT_SECONDS,
    SESSION_STATE_ROOT,
    Runtime,
    RuntimeConfig,
    RuntimeResources,
    session_dir,
)
from hud.utils.process import finish_output, stream_output

from .compose import SECCOMP_PROFILE, load_compose, stage
from .serve import CONTROL_PORT, serve_command

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence

    import modal

    from hud.types.task import Task

logger = logging.getLogger("hud.runtimes")

_SESSION_ARCHIVE = "/runtime/session.tar.gz"


@dataclass(frozen=True, slots=True, kw_only=True)
class ModalEndpoint(Runtime):
    transports_sessions: ClassVar[bool] = True

    sandbox: modal.Sandbox
    compose_command: str | None

    async def _exec(self, command: str) -> str:
        if self.compose_command is not None:
            command = f"CONTAINER=$({self.compose_command} ps --quiet main); {command}"
        process = await self.sandbox.exec.aio("sh", "-c", command)
        returncode = await process.wait.aio()
        stdout = await process.stdout.read.aio()
        if returncode != 0:
            raise RuntimeError((await process.stderr.read.aio()).strip())
        return stdout

    @asynccontextmanager
    async def snapshot_session(self, session_id: str) -> AsyncGenerator[Path | None]:
        session = str(session_dir(session_id))
        with tempfile.TemporaryDirectory(prefix="hud-session-") as directory:
            destination = Path(directory) / "session.tar.gz"
            if self.compose_command is None:
                root = session
                command = ""
                check = f"if [ -d {root} ]; then printf 1; fi"
            else:
                root = "/runtime/session-export"
                command = (
                    f"rm -rf {root} && mkdir -p {root} && "
                    f'docker cp "$CONTAINER":{session}/. {root} && '
                )
                check = f'docker exec "$CONTAINER" test -d {session} && printf 1 || true'
            if not (await self._exec(check)).strip():
                yield None
                return
            command += (
                f"if find {root} -mindepth 1 ! -type f ! -type d -print -quit | grep -q .; "
                "then echo 'runtime session contains an unsupported entry' >&2; exit 1; fi; "
                f"tar -czf {_SESSION_ARCHIVE} -C {root} ."
            )
            await self._exec(command)
            await self.sandbox.filesystem.copy_to_local.aio(_SESSION_ARCHIVE, destination)
            yield destination

    async def restore_session(self, session_id: str, source: Path) -> None:
        session = str(session_dir(session_id))
        await self.sandbox.filesystem.copy_from_local.aio(source, _SESSION_ARCHIVE)
        if self.compose_command is None:
            command = (
                f"rm -rf {session} && mkdir -p {session} && "
                f"tar -xzf {_SESSION_ARCHIVE} -C {session}"
            )
        else:
            command = (
                "rm -rf /runtime/session-import && mkdir -p /runtime/session-import && "
                f"tar -xzf {_SESSION_ARCHIVE} -C /runtime/session-import && "
                f'docker exec "$CONTAINER" sh -c "rm -rf {session} && mkdir -p {session}" && '
                f'docker cp /runtime/session-import/. "$CONTAINER":{session}'
            )
        await self._exec(command)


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
        port: int = CONTROL_PORT,
        runtime_config: RuntimeConfig | dict[str, Any] | None = None,
        env_vars: Mapping[str, str] | None = None,
        sandbox_secrets: Sequence[modal.Secret] | None = None,
        registry_secret: modal.Secret | None = None,
    ) -> None:
        if app is not None and app_name is not None:
            raise ValueError("ModalRuntime accepts either app or app_name, not both")
        self.image_name = image_name
        self.port = port
        self.env_vars = dict(env_vars or {})
        self.sandbox_secrets = tuple(sandbox_secrets or ())
        self.registry_secret = registry_secret
        self.workdir = workdir
        self.command = (
            tuple(command)
            if command is not None
            else ("sh", "-c", f'PATH="$PWD/.venv/bin:$PATH" {serve_command("env.py", port)}')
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

    @asynccontextmanager
    async def __call__(self, task: Task) -> AsyncGenerator[Runtime]:
        import modal

        config = (self.runtime_config or RuntimeConfig()).with_overrides(task.runtime_config)
        if config.volumes is not None:
            raise ValueError("ModalRuntime does not support runtime_config.volumes")
        resources = config.resources or RuntimeResources()
        resources.require_support("ModalRuntime", {"cpu", "memory_mb", "gpu"})
        gpu = resources.gpu
        gpu_type = gpu.type if gpu is not None else None
        if isinstance(gpu_type, list):
            if len(gpu_type) > 1:
                raise ValueError("ModalRuntime does not support alternative GPU types")
            gpu_type = gpu_type[0]
        project = config.compose
        compose = None
        if project is not None:
            compose = project.document
            if not isinstance(compose, Path):
                raise ValueError("ModalRuntime requires compose as a local file path")
            compose = compose.resolve()
        if compose is not None and gpu is not None:
            raise ValueError(
                "ModalRuntime cannot attach GPUs to services inside Docker-in-Docker; "
                "use a materialized image or omit runtime_config.compose"
            )
        if compose is not None and self.sandbox_secrets:
            raise ValueError(
                "ModalRuntime sandbox secrets require an image runtime; attaching them to "
                "the outer Docker-in-Docker sandbox would not expose them to main"
            )
        compose_config = load_compose(compose) if compose is not None else None
        if compose is not None:
            image = modal.Image.from_registry("docker:28.3.3-dind")
        elif config.image is not None:
            image = (
                modal.Image.from_id(config.image.removeprefix("modal://"))
                if config.image.startswith("modal://")
                else modal.Image.from_registry(config.image, secret=self.registry_secret)
            )
        elif self.image_name is not None:
            image = modal.Image.from_name(self.image_name)
        elif self._image is None:
            raise ValueError(
                "ModalRuntime requires image=, image_name=, runtime_config.image, "
                "or runtime_config.compose"
            )
        else:
            image = self._resolved

        app = self.app
        if app is None:
            app = await modal.App.lookup.aio(self.app_name, create_if_missing=True)
        if image is None:
            assert self._image is not None
            if self._resolved is None:
                async with self._image_lock:
                    if self._resolved is None:
                        await self._image.build.aio(app=app)
                        self._resolved = self._image
            image = self._image

        sandbox_kwargs: dict[str, Any] = {}
        if compose is not None:
            sandbox_kwargs["cpu"] = max(resources.cpu or 0, 4.0)
            sandbox_kwargs["memory"] = max(resources.memory_mb or 0, 8192)
        else:
            if resources.cpu is not None:
                sandbox_kwargs["cpu"] = resources.cpu
            if resources.memory_mb is not None:
                sandbox_kwargs["memory"] = resources.memory_mb
            if self.env_vars:
                sandbox_kwargs["env"] = self.env_vars
            if self.sandbox_secrets:
                sandbox_kwargs["secrets"] = self.sandbox_secrets
        if gpu is not None:
            gpu_type = gpu_type or "any"
            sandbox_kwargs["gpu"] = gpu_type if gpu.count == 1 else f"{gpu_type}:{gpu.count}"

        agent_timeout = (task.agent_config or {}).get("timeout_seconds")
        run_timeout = 3600 + (math.ceil(agent_timeout) if agent_timeout is not None else 0)
        ready_timeout = READY_TIMEOUT_SECONDS
        if config.limits is not None:
            run_timeout = config.limits.run_timeout_s or run_timeout
            ready_timeout = config.limits.startup_timeout_s or ready_timeout

        command = (
            ()
            if compose is not None
            else (
                "sh",
                "-c",
                f'mkdir -p {SESSION_STATE_ROOT} && exec "$@"',
                "hud-runtime",
                *self.command,
            )
        )
        sb = await modal.Sandbox.create.aio(
            *command,
            app=app,
            image=image,
            workdir=None if compose is not None else self.workdir,
            unencrypted_ports=[self.port],
            readiness_probe=(None if compose is not None else modal.Probe.with_tcp(self.port)),
            # Modal types both timeouts as int seconds; floats raise at proto encode.
            timeout=run_timeout,
            runtime="vm" if compose is not None else None,
            **sandbox_kwargs,
        )
        output_tasks: tuple[asyncio.Task[None], ...] = ()
        if compose is None:
            output_tasks = (
                asyncio.create_task(stream_output(sb.stdout, sys.stdout)),
                asyncio.create_task(stream_output(sb.stderr, sys.stderr)),
            )
        compose_command: str | None = None
        try:
            if project is None:
                await sb.wait_until_ready.aio(timeout=ready_timeout)
            else:
                assert compose is not None
                project_root = project.root if isinstance(project.root, Path) else compose.parent
                compose_path = (
                    PurePosixPath("/hud/project")
                    / compose.relative_to(project_root.resolve()).as_posix()
                )
                compose_command = (
                    f"docker compose --project-directory {shlex.quote(str(compose_path.parent))} "
                    f"--file {shlex.quote(str(compose_path))} "
                    "--file /hud/override.json --file /hud/ports.yaml"
                )
                with stage(
                    config,
                    f"{self.port}:{self.port}",
                    seccomp="/hud/docker-seccomp.json",
                    service_socket=("/var/run/docker.sock" if project.service_access else None),
                    env_vars=self.env_vars,
                    archive=True,
                ) as files:
                    for name in ("project.tar.gz", "override.json", "ports.yaml"):
                        await sb.filesystem.copy_from_local.aio(files / name, f"/hud/{name}")
                    await sb.filesystem.copy_from_local.aio(
                        SECCOMP_PROFILE, "/hud/docker-seccomp.json"
                    )
                assert compose_config is not None
                awaited = compose_config.healthchecked_services()
                command = (
                    "mkdir -p /hud/project /runtime && "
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
                    async with asyncio.timeout(ready_timeout):
                        process = await sb.exec.aio("sh", "-c", command, timeout=ready_timeout)
                        returncode = await process.wait.aio()
                except TimeoutError:
                    raise TimeoutError(
                        f"Modal Compose startup timed out after {ready_timeout} seconds"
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
            host, port = (await sb.tunnels.aio())[self.port].tcp_socket
            yield ModalEndpoint(
                url=f"tcp://{host}:{port}",
                ready_timeout=ready_timeout,
                config=config if config != RuntimeConfig() else None,
                sandbox=sb,
                compose_command=compose_command,
            )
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
