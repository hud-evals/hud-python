from __future__ import annotations

import asyncio
import contextlib
import math
import re
import socket
import sys
from ipaddress import ip_network
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from hud.types.runtime import Process, Runtime, RuntimeConfig, RuntimeLimits, RuntimeResources
from hud.utils.futures import settle
from hud.utils.process import finish_output, inherit_environment, stream_output

from .docker import run_project
from .files import require_free_disk, tar_in, tar_out
from .process import grouped

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    import modal
    from modal.io_streams import StreamReader

    from hud.types.runtime import Streams, Terminal
    from hud.types.task import Task

_AS_USER: Final = """
user=${1%%:*}; group=${1#"$user"}; group=${group#:}; shift
IFS=: read -r name _ uid gid _ HOME _ <<END
$(grep -E "^$user:|^[^:]*:[^:]*:$user:" /etc/passwd)
END
export HOME="${HOME:-/}"
if setpriv --help 2>&1 | grep -q reuid; then
  groups=--clear-groups
  [ -z "$name" ] || [ -n "$group" ] || groups=--init-groups
  exec setpriv --reuid "${uid:-$user}" --regid "${group:-${gid:-0}}" "$groups" -- "$@"
fi
[ -z "$group" ] || { echo "running as $user:$group needs setpriv from util-linux" >&2; exit 1; }
exec su -s /bin/sh -c 'exec "$0" "$@"' -- "${name:-$user}" "$@"
"""


class _Sandbox(Runtime):
    def __init__(self, sandbox: modal.Sandbox, config: RuntimeConfig) -> None:
        self.name = f"modal://{sandbox.object_id}"
        self.config = config
        self._sandbox = sandbox
        self._allowed: list[str] | None = None
        self._relayed: list[modal.OutboundRoute] = []

    @contextlib.asynccontextmanager
    async def start(
        self,
        argv: Sequence[str],
        /,
        *,
        service: str = "main",
        user: str | int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AsyncGenerator[Process]:
        from modal.exception import Error

        if service != "main":
            raise ValueError(f"{self.name} runs no services, so it has no {service!r}")
        variables: dict[str, str | None] = {**(env or {})}
        begin = 'echo $$; exec "$@"'
        if terminal is not None:
            variables["TERM"] = terminal.kind
            begin = f"stty rows {terminal.rows} cols {terminal.columns}; {begin}"
        command = ["sh", "-c", begin, "sh", *argv]
        if user is not None:
            command = ["sh", "-c", _AS_USER, "sh", str(user), *command]
        running = await self._sandbox.exec.aio(
            *command, workdir=cwd, env=variables, text=False, pty=terminal is not None
        )
        here, there = socket.socketpair()
        stdout, stdin = await asyncio.open_connection(sock=here)
        typed, printed = await asyncio.open_connection(sock=there, limit=2**20)
        stderr = asyncio.StreamReader()

        async def type_in() -> None:
            with contextlib.suppress(Error):
                while chunk := await typed.read(2**20):
                    running.stdin.write(chunk)
                    await running.stdin.drain.aio()
                running.stdin.write_eof()
                await running.stdin.drain.aio()

        async def print_out(source: StreamReader[bytes]) -> None:
            async for chunk in source:
                printed.write(chunk)
                await printed.drain()
            printed.write_eof()

        async def print_errors(source: StreamReader[bytes]) -> None:
            async for chunk in source:
                stderr.feed_data(chunk)
            stderr.feed_eof()

        async def kill(command: str) -> None:
            killing = await self._sandbox.exec.aio("sh", "-c", command)
            if await killing.wait.aio():
                problem = (await killing.stderr.read.aio()).strip()
                raise RuntimeError(f"{self.name}: cannot end a command: {problem}")

        carrying = [
            asyncio.create_task(type_in()),
            asyncio.create_task(print_out(running.stdout)),
            asyncio.create_task(print_errors(running.stderr)),
        ]
        try:
            process = Process(stdin, stdout, stderr, running.wait.aio)
            async with grouped(process, self.name, kill) as started:
                yield started
        finally:
            for task in carrying:
                task.cancel()
            await settle(carrying)
            stdin.close()
            printed.close()
            stderr.feed_eof()

    async def copy_in(self, source: Path, target: str, /) -> None:
        await tar_in(self, source, target)

    async def copy_out(
        self, source: str, target: Path, /, *, service: str = "main", exclude: Sequence[str] = ()
    ) -> None:
        await tar_out(self, source, target, service=service, exclude=exclude)

    async def connect(self, port: int, /) -> Streams:
        code = await self._sandbox.poll.aio()
        if code is not None:
            raise RuntimeError(f"{self.name} exited with code {code} before it served port {port}")
        host, public = (await self._sandbox.tunnels.aio())[port].tcp_socket
        return await asyncio.open_connection(host, public)

    async def use_network(self, name: str, /) -> None:
        self._allowed = self.config.networks[name]
        await self._sandbox.set_outbound_policy.aio(_policy(self._allowed, self._relayed))

    @contextlib.asynccontextmanager
    async def relay(self, url: str, headers: Mapping[str, str], /) -> AsyncGenerator[str]:
        import modal

        target = urlsplit(url)
        if target.scheme != "https" or target.port not in (None, 443) or target.hostname is None:
            raise ValueError(f"Modal relays only https on port 443, not {url!r}")
        if self.config.resources is not None and self.config.resources.gpu is not None:
            raise ValueError("Modal cannot relay a model to a sandbox with a GPU")
        added = {name: value.replace("$", "$$") for name, value in headers.items()}
        route = modal.OutboundRoute.https(
            domains=[target.hostname], header_replacements=[{"headers": added}]
        )
        self._relayed.append(route)
        try:
            await self._sandbox.set_outbound_policy.aio(_policy(self._allowed, self._relayed))
            yield url
        finally:
            self._relayed.remove(route)
            await self._sandbox.set_outbound_policy.aio(_policy(self._allowed, self._relayed))


def _policy(
    allowed: Sequence[str] | None, relayed: Sequence[modal.OutboundRoute]
) -> modal.OutboundPolicy:
    import modal

    others = modal.OutboundRoute.any()
    routes = [*relayed]
    if allowed is not None:
        others = others.block()
        addresses: list[str] = []
        domains: list[str] = []
        for host in allowed:
            try:
                addresses.append(str(ip_network(host)))
            except ValueError:
                domains.append(host)
        if domains:
            routes.append(modal.OutboundRoute.tls(domains=domains))
        if addresses:
            routes.append(modal.OutboundRoute.ip(cidrs=addresses))
    return modal.OutboundPolicy(routes=[*routes, others], allow_tls_decryption=True)


class ModalRuntime:
    """Makes each runtime a Modal sandbox, a virtual machine of its own for a Compose project."""

    def __init__(
        self,
        image: modal.Image | str | None = None,
        *,
        app: modal.App | str = "hud-envs",
        runtime_config: RuntimeConfig | None = None,
        secrets: Sequence[modal.Secret] = (),
        registry_secret: modal.Secret | None = None,
    ) -> None:
        base = RuntimeConfig(image=image) if isinstance(image, str) else RuntimeConfig()
        self.runtime_config = base.with_overrides(runtime_config)
        self.image = None if isinstance(image, str) else image
        self.app = app
        self.secrets = secrets
        self.registry_secret = registry_secret

    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]:
        import modal

        config = self.runtime_config.with_overrides(task.runtime_config)
        resources = config.resources or RuntimeResources()
        if config.compose is not None:
            image = modal.Image.from_registry("docker:28.3.3-dind")
        elif config.image is None:
            image = self.image
        elif config.image.startswith("modal://"):
            image = modal.Image.from_id(config.image.removeprefix("modal://"))
        else:
            image = modal.Image.from_registry(config.image, secret=self.registry_secret)
        if image is None:
            raise ValueError("ModalRuntime needs an image or a Compose project")
        if refused := [name for name in ("os", "tpu") if getattr(resources, name) is not None]:
            raise ValueError(f"Modal cannot provide {' or '.join(refused)}")
        if config.volumes is not None:
            raise ValueError("ModalRuntime does not support runtime_config.volumes")
        if config.compose is not None and resources.gpu is not None:
            raise ValueError("Modal cannot give a GPU to a Compose project")
        if config.compose is not None and self.secrets:
            raise ValueError("ModalRuntime's secrets do not reach a Compose project")
        return self._run(image, config, resources, task)

    @contextlib.asynccontextmanager
    async def _run(
        self, image: modal.Image, config: RuntimeConfig, resources: RuntimeResources, task: Task
    ) -> AsyncGenerator[Runtime]:
        import modal

        limits = config.limits or RuntimeLimits()
        steps = (task, *task.then)
        turns = sum((each.timeout or 0) + each.grading_timeout for each in steps)
        options: dict[str, Any] = {
            "timeout": limits.run_timeout_s or 3600 + math.ceil(turns),
            "cpu": resources.cpu,
            "memory": resources.memory_mb,
        }
        if config.compose is not None:
            options["cpu"] = max(resources.cpu or 0, 4.0)
            options["memory"] = max(resources.memory_mb or 0, 8192)
            options["runtime"] = "vm"
        else:
            options["env"] = config.env
            options["secrets"] = self.secrets
            options["unencrypted_ports"] = task.ports
            options["outbound_policy"] = _policy(None, ())
            if (gpu := resources.gpu) is not None:
                kinds = gpu.type if isinstance(gpu.type, list) else [gpu.type or "any"]
                options["gpu"] = [f"{kind}:{gpu.count}" for kind in kinds]
        app = self.app
        if isinstance(app, str):
            app = await modal.App.lookup.aio(app, create_if_missing=True)
        command = () if config.compose else config.command or ()
        await image.build.aio(app)
        creating = asyncio.create_task(
            modal.Sandbox.create.aio(*command, app=app, image=image, **options)
        )
        printing: list[asyncio.Task[None]] = []

        async def end() -> None:
            await (await asyncio.shield(creating)).terminate.aio()

        try:
            sandbox = await asyncio.shield(creating)
            printing = [
                asyncio.create_task(stream_output(sandbox.stdout, sys.stdout)),
                asyncio.create_task(stream_output(sandbox.stderr, sys.stderr)),
            ]
            runtime = _Sandbox(sandbox, config)
            try:
                await sandbox.wait_until_ready.aio(timeout=limits.startup_timeout_s)
            except (modal.exception.ConflictError, modal.exception.NotFoundError) as exc:
                await sandbox.wait.aio(raise_on_termination=False)
                raise RuntimeError(
                    f"{runtime.name} exited with code {sandbox.returncode} as it started; "
                    "its image, or RuntimeConfig.command, must name a command that keeps running"
                ) from exc
            if config.compose is None:
                if resources.storage_mb is not None:
                    await require_free_disk(runtime, resources.storage_mb)
                yield runtime
                return
            there = Path("/hud/project")
            await runtime.copy_in(config.compose.root, str(there))
            up = ("sh", "-c", "until docker info >/dev/null 2>&1; do sleep 0.5; done")
            if (await runtime.run(up, timeout=limits.startup_timeout_s)).timed_out:
                raise RuntimeError(f"{runtime.name}: its Docker daemon did not start")
            moved = config.compose.model_copy(update={"root": there})
            text = (config.compose.root / config.compose.file).read_text("utf-8")
            named = re.findall(r"\$\{?([A-Za-z_]\w*)", text)
            ours = inherit_environment()
            variables = {name: ours[name] for name in named if name in ours}
            config = config.model_copy(update={"compose": moved})
            nested = task.nested_sandbox
            async with run_project(
                runtime, config, nested=nested, ports=(), variables=variables
            ) as main:
                yield main
        finally:
            try:
                await end()
            except asyncio.CancelledError:
                await end()
                raise
            finally:
                await finish_output(*printing)
