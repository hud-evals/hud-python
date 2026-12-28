from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import secrets
import sys
from itertools import count
from pathlib import Path
from posixpath import normpath
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlsplit

from hud.types.runtime import (
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    RuntimeResources,
    Terminal,
    UnsafeFilesError,
)
from hud.utils.process import finish_output, inherit_environment, stream_output

from .files import receive_files, require_free_disk, send_files
from .machine import ThisMachine
from .process import grouped

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Process, Streams
    from hud.types.task import Task

_MAIN: Final = "main"
_BESIDE: Final = "hud-beside"
_BESIDE_FOLDER: Final = Path(__file__).parent / "beside"
_BESIDE_MARK: Final = "114514"
_SECCOMP: Final = Path(__file__).parent / "docker-seccomp.json"
_HOLDS_DOCKER: Final = {"/", "/run", "/var", "/var/run"}
_NETWORK_SETTINGS: Final = {"networks", "hostname", "extra_hosts", "dns", "dns_search", "dns_opt"}
_LIFTS_NETWORK_RULES: Final = {"ALL", "NET_ADMIN", "NET_RAW", "SYS_ADMIN", "SYS_MODULE"}


async def _docker(machine: Runtime, *args: str, env: Mapping[str, str] | None = None) -> str:
    done = await machine.run(("docker", *args), env=env)
    if done.returncode:
        problem = done.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"docker {args[0]} failed: {problem}")
    return done.stdout.decode()


class _Project(Runtime):
    def __init__(
        self,
        machine: Runtime,
        config: RuntimeConfig,
        folder: str,
        compose: Sequence[str],
        env: Mapping[str, str],
    ) -> None:
        self.name = f"docker://{Path(folder).name}"
        self.config = config
        self.compose = ("compose", *compose)
        self._machine = machine
        self._folder = folder
        self._env = env
        self._startup = (config.limits or RuntimeLimits()).startup_timeout_s
        self._containers: dict[str, str] = {}
        self._published: dict[int, int] = {}
        self.connections = contextlib.AsyncExitStack()
        self._starting = asyncio.Lock()
        self._allowed: Collection[str] | None = None
        self._relayed: list[str] = []
        self._relay_ports = count(41000)

    async def up(self, ports: Sequence[int]) -> None:
        compose = (self._machine, *self.compose)
        try:
            async with asyncio.timeout(self._startup):
                await _docker(*compose, "up", "--detach", "--wait", env=self._env)
            listing = ("ps", "--all", "--format", "{{.Service}} {{.ID}}")
            listed = await _docker(*compose, *listing, env=self._env)
            self._containers = dict(line.split() for line in listed.splitlines())
            holds_network = self._containers.get(_BESIDE, self._containers[_MAIN])
            for port in ports:
                where = await _docker(self._machine, "port", holds_network, str(port))
                self._published[port] = int(where.splitlines()[0].rpartition(":")[2])
        except TimeoutError:
            raise RuntimeError(f"the containers did not start within {self._startup}s") from None
        except RuntimeError as exc:
            logs = await _docker(*compose, "logs", "--tail", "50", env=self._env)
            raise RuntimeError(f"{exc}\n{logs}".strip()) from exc

    async def remove(self) -> None:
        down = ["--profile", _BESIDE, "down", "--volumes", "--timeout", "0"]
        if self.config.compose:
            down += ["--rmi", "local"]
        await _docker(self._machine, *self.compose, *down, env=self._env)

    @contextlib.asynccontextmanager
    async def start(
        self,
        argv: Sequence[str],
        /,
        *,
        service: str = _MAIN,
        user: str | int | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AsyncGenerator[Process]:
        variables = {**(env or {}), **({"TERM": terminal.kind} if terminal else {})}
        passed = {f"HUD_{name}": value for name, value in variables.items()}
        options = [option for name in passed for option in ("--env", name)]
        if terminal is not None:
            options.append("--tty")
        if user is not None:
            options += ["--user", str(user)]
        if cwd is not None:
            options += ["--workdir", cwd]
        exports = "".join(f'export {n}="$HUD_{n}"; unset HUD_{n}; ' for n in variables)
        command = ("sh", "-c", f'{exports}echo $$; exec "$@"', "sh", *argv)
        container = await self._beside() if service == _BESIDE else self._containers[service]
        async with self._machine.start(
            ("docker", "exec", "--interactive", *options, container, *command),
            env=passed,
            terminal=terminal,
        ) as process:

            async def kill(command: str) -> None:
                await _docker(self._machine, "exec", "--user", "0", container, "sh", "-c", command)

            async with grouped(process, f"{self.name} {service}", kill) as started:
                yield started

    async def copy_in(self, source: Path, target: str, /) -> None:
        command = ("docker", "cp", "-", f"{self._containers[_MAIN]}:/")
        async with self._machine.start(command) as process:
            await send_files(process, source, target)

    async def copy_out(
        self, source: str, target: Path, /, *, service: str = _MAIN, exclude: Sequence[str] = ()
    ) -> None:
        command = ("docker", "cp", f"{self._containers[service]}:{source}", "-")
        async with self._machine.start(command) as process:
            try:
                problem = await receive_files(process, target, exclude)
            except UnsafeFilesError as exc:
                raise UnsafeFilesError(f"{source} in {service!r}: {exc}") from exc
            if "Could not find" in problem:
                raise FileNotFoundError(f"{source} is not in {service!r}")
            if problem:
                raise RuntimeError(f"{self.name}: cannot copy {source}: {problem}")

    async def _beside(self) -> str:
        async with self._starting:
            if _BESIDE not in self._containers:
                await _build_beside(self._machine)
                up = ("up", "--detach", "--no-recreate", "--no-deps", _BESIDE)
                await _docker(self._machine, *self.compose, *up, env=self._env)
                self._containers[_BESIDE] = f"{Path(self._folder).name}-{_BESIDE}-1"
        return self._containers[_BESIDE]

    async def connect(self, port: int, /) -> Streams:
        if port in self._published:
            dialling = asyncio.ensure_future(self._machine.connect(self._published[port]))
            try:
                async with asyncio.timeout(self._startup):
                    while not (await asyncio.wait((dialling,), timeout=1))[0]:
                        await self._check_main(port)
            except TimeoutError:
                raise ConnectionError(
                    f"{self.name}: nothing listens on {port} after {self._startup}s"
                ) from None
            finally:
                dialling.cancel()
            return await dialling
        await self._wait_for_port(port)
        dial = ("socat", "-t600", "-", f"TCP:127.0.0.1:{port}")
        process = await self.connections.enter_async_context(self.start(dial, service=_BESIDE))
        return process.stdout, process.stdin

    async def _check_main(self, port: int) -> None:
        main = self._containers[_MAIN]
        state = "{{.State.Running}} {{.State.ExitCode}}"
        running, code = (await _docker(self._machine, "inspect", "--format", state, main)).split()
        if running == "false":
            logs = await self._machine.run(("sh", "-c", f"docker logs --tail 40 {main} 2>&1"))
            raise RuntimeError(
                f"{self.name} exited with code {code} before it served port {port}:\n"
                f"{logs.stdout.decode(errors='replace').strip()}"
            )

    async def _wait_for_port(self, port: int) -> None:
        dial = f"socat -u OPEN:/dev/null TCP:127.0.0.1:{port} 2>/dev/null"
        waiting = ("sh", "-c", f"until {dial}; do sleep 0.1; done")
        if (await self.run(waiting, service=_BESIDE, timeout=self._startup)).timed_out:
            raise ConnectionError(f"{self.name}: nothing listens on {port} after {self._startup}s")

    async def use_network(self, name: str, /) -> None:
        self._allowed = self.config.networks[name]
        await self._apply_network()

    async def _apply_network(self) -> None:
        script = ("sh", "/hud/limit.sh")
        if self._allowed is None:
            if _BESIDE in self._containers:
                await self.run((*script, "open"), service=_BESIDE)
            return
        listed = (*self.compose, "ps", "--quiet")
        containers = (await _docker(self._machine, *listed, env=self._env)).split()
        shape = ("inspect", "--format", "{{json .NetworkSettings.Networks}}")
        joined = (await _docker(self._machine, *shape, *containers)).splitlines()
        addresses = [
            network["IPAddress"] for line in joined for network in json.loads(line).values()
        ]
        lists = {
            "PROJECT": ", ".join(["127.0.0.1", *filter(None, addresses)]),
            "HOSTS": "\n".join(self._allowed),
            "NAMES": "\n".join([*self._allowed, *self._containers, *self._relayed]),
        }
        done = await self.run(script, service=_BESIDE, env=lists, timeout=self._startup)
        if done.returncode != 0:
            raise RuntimeError(
                f"{self.name}: cannot limit the network: {done.stderr.decode(errors='replace')}"
            )

    @contextlib.asynccontextmanager
    async def relay(self, url: str, headers: Mapping[str, str], /) -> AsyncGenerator[str]:
        port = next(self._relay_ports)
        target = urlsplit(url)
        host = cast("str", target.hostname)
        secure = target.scheme == "https"
        upstream: dict[str, Any] = {
            "name": "upstream",
            "addr": f"{host}:{target.port or (443 if secure else 80)}",
            "http": {"host": target.netloc, "requestHeader": {**headers}},
        }
        if secure:
            upstream["tls"] = {"secure": True, "serverName": host}
        service = {
            "name": "relay",
            "addr": f"127.0.0.1:{port}",
            "metadata": {"so_mark": _BESIDE_MARK},
            "handler": {"type": "tcp", "metadata": {"sniffing": True}},
            "listener": {"type": "tcp"},
            "forwarder": {"nodes": [upstream]},
        }
        file = f"/run/relay-{port}.json"
        serve = ("sh", "-c", f"umask 077; cat > {file}; exec gost -C {file}")
        self._relayed.append(host)
        try:
            await self._apply_network()
            async with self.start(serve, service=_BESIDE) as proxy:
                proxy.stdin.write(json.dumps({"services": [service]}).encode())
                proxy.stdin.write_eof()
                await self._wait_for_port(port)
                yield f"http://127.0.0.1:{port}{target.path}"
        finally:
            self._relayed.remove(host)


def _beside_image() -> str:
    files = (file.read_bytes() for file in sorted(_BESIDE_FOLDER.iterdir()))
    return f"{_BESIDE}:{hashlib.sha256(b''.join(files)).hexdigest()[:12]}"


async def _build_beside(machine: Runtime) -> None:
    image = _beside_image()
    if (await machine.run(("docker", "image", "inspect", image))).returncode:
        async with machine.start(("docker", "build", "--quiet", "--tag", image, "-")) as building:
            await send_files(building, _BESIDE_FOLDER, "/")


def _limit(services: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    mode = services[_MAIN].get("network_mode", "")
    if mode == "host" or mode.startswith(("service:", "container:")):
        raise ValueError(f"the network of 'main' cannot be limited with network_mode {mode!r}")
    moved = [
        name
        for name, each in services.items()
        if name == _MAIN or not each.keys() & {"network_mode", "networks"}
    ]
    found = [*moved]
    for joined in found:
        found += [
            name
            for name, each in services.items()
            if each.get("network_mode") == f"service:{joined}"
        ]
    for name in found:
        added = {cap.upper().removeprefix("CAP_") for cap in services[name].get("cap_add", ())}
        lifts = sorted(added & _LIFTS_NETWORK_RULES)
        if services[name].get("privileged"):
            lifts.append("privileged")
        mounts = [
            normpath(f"//{volume['source']}")
            for volume in services[name].get("volumes", ())
            if volume["type"] == "bind"
        ]
        lifts += [each for each in mounts if each in _HOLDS_DOCKER or each.endswith("docker.sock")]
        if lifts:
            raise ValueError(
                f"service {name!r} could lift the limits on the network with {', '.join(lifts)}; "
                "remove that from its Compose file"
            )
    limited: dict[str, dict[str, Any]] = {name: {"cap_drop": ["NET_RAW"]} for name in found}
    for name in moved:
        limited[name]["network_mode"] = f"service:{_BESIDE}"
    beside = {key: services[_MAIN][key] for key in services[_MAIN].keys() & _NETWORK_SETTINGS}
    if mode:
        return limited | {_BESIDE: beside | {"network_mode": mode}}
    networks = beside.get("networks") or {"default": None}
    named = {
        network: {**(joined or {}), "aliases": [*(joined or {}).get("aliases", ()), *moved]}
        for network, joined in networks.items()
    }
    return limited | {_BESIDE: beside | {"networks": named}}


def _overlays(
    config: RuntimeConfig,
    seccomp: str | None,
    ports: Sequence[int],
    limited: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    resources = config.resources or RuntimeResources()
    volumes = config.volumes or ()
    under = {
        "image": config.image or (config.compose and config.compose.image),
        "command": [word.replace("$", "$$") for word in config.command or ()],
    }
    over = {
        "environment": {name: value.replace("$", "$$") for name, value in config.env.items()},
        "cpus": resources.cpu,
        "mem_limit": f"{resources.memory_mb}m" if resources.memory_mb else None,
        "gpus": [{"count": resources.gpu.count}] if resources.gpu else None,
        "volumes": [
            {
                "type": "volume",
                "source": volume.name,
                "target": volume.path,
                "read_only": True,
                "volume": {"nocopy": True, "subpath": volume.sub_path or ""},
            }
            for volume in volumes
        ],
    }
    if seccomp is not None:
        over["security_opt"] = [
            f"seccomp={seccomp}",
            "systempaths=unconfined",
            "apparmor=unconfined",
        ]
    beside = {"image": _beside_image(), "init": True, "cap_add": ["NET_ADMIN"]}
    if not limited:
        beside |= {"profiles": [_BESIDE], "network_mode": f"service:{_MAIN}"}
    services = {_MAIN: {key: value for key, value in over.items() if value}, _BESIDE: beside}
    for name, limits in limited.items():
        services[name] = {**services.get(name, {}), **limits}
    if ports:
        published = [{"target": port, "host_ip": "127.0.0.1"} for port in ports]
        services[_BESIDE if limited else _MAIN]["ports"] = published
    return (
        {"services": {_MAIN: {key: value for key, value in under.items() if value}}},
        {
            "services": services,
            "volumes": {volume.name: {"external": True} for volume in volumes},
        },
    )


@contextlib.asynccontextmanager
async def run_project(
    machine: Runtime,
    config: RuntimeConfig,
    *,
    nested: bool,
    ports: Sequence[int],
    variables: Mapping[str, str],
) -> AsyncGenerator[Runtime]:
    """``config`` as a Compose project on ``machine``, whose file there reads ``variables``."""
    project = str(config.compose.root / config.compose.file) if config.compose else None
    env = {
        name: value
        for name, value in config.env.items()
        if name not in ("PATH", "HOME") and not name.startswith("DOCKER_")
    } | dict(variables)
    name = f"hud-{secrets.token_hex(6)}"
    if config.compose and config.compose.variables:
        env |= config.compose.variables
    services: dict[str, Any] = {_MAIN: {}}
    if project:
        read = ("--file", project, "config", "--no-consistency", "--no-normalize")
        read += ("--format", "json")
        services |= json.loads(await _docker(machine, "compose", *read, env=env))["services"]
    dropped = {name: [*service.keys() & {"ports"}] for name, service in services.items()}
    limited: dict[str, dict[str, Any]] = {}
    if any(hosts is not None for hosts in config.networks.values()):
        limited = _limit(services)
        await _build_beside(machine)
        dropped[_MAIN] += services[_MAIN].keys() & _NETWORK_SETTINGS
        for service in limited.keys() & services.keys():
            dropped[service] += services[service].keys() & {"expose"}
    folder = f"/tmp/{name}"  # noqa: S108
    prepare = f"""set -e
        folder={folder}
        mkdir -m 700 "$folder"
        printf '%s' "$UNDER" > "$folder/under.json"
        printf '%s' "$CLOSED" > "$folder/closed.yaml"
        printf '%s' "$OVER" > "$folder/over.json"
        printf '%s' "$SECCOMP" > "$folder/seccomp.json"
        """
    under, over = _overlays(config, f"{folder}/seccomp.json" if nested else None, ports, limited)
    files = {
        "UNDER": json.dumps(under),
        "CLOSED": "services:"
        + "".join(
            f"\n  {name}: {{{', '.join(f'{key}: !reset null' for key in keys)}}}"
            for name, keys in dropped.items()
        ),
        "OVER": json.dumps(over),
        "SECCOMP": _SECCOMP.read_text() if nested else "",
    }
    layers = [f"{folder}/under.json", f"{folder}/over.json"]
    if project:
        layers[1:1] = [project, f"{folder}/closed.yaml"]
    compose = ["--progress", "quiet", "--project-name", name, "--project-directory"]
    compose.append(str(Path(project).parent) if project else folder)
    compose += [option for file in layers for option in ("--file", file)]
    runtime = _Project(machine, config, folder, compose, env)
    printing: asyncio.Task[None] | None = None
    try:
        prepared = await machine.run(("sh", "-c", prepare), env=files)
        if prepared.returncode:
            raise RuntimeError(
                f"cannot prepare a runtime: {prepared.stderr.decode(errors='replace')}"
            )
        try:
            await runtime.up(ports)
            if (resources := config.resources) is not None and resources.storage_mb is not None:
                await require_free_disk(runtime, resources.storage_mb)
            logs = ("docker", *runtime.compose, "logs", "--follow", "--no-color")
            merged = ("sh", "-c", 'exec "$@" 2>&1', "sh", *logs)
            async with machine.start(merged, env=env) as following, runtime.connections:
                printing = asyncio.create_task(stream_output(following.stdout, sys.stdout))
                yield runtime
        finally:
            if printing is not None:
                await finish_output(printing)
            try:
                await runtime.remove()
            except asyncio.CancelledError:
                await runtime.remove()
                raise
    finally:
        await machine.run(("rm", "-rf", folder))


class DockerRuntime:
    """Makes each runtime a Compose project of its own on this machine's Docker."""

    def __init__(
        self,
        image: str | None = None,
        *,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        base = RuntimeConfig() if image is None else RuntimeConfig(image=image)
        self.runtime_config = base.with_overrides(runtime_config)

    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]:
        config = self.runtime_config.with_overrides(task.runtime_config)
        if config.image is None and config.compose is None:
            raise ValueError("DockerRuntime needs an image or a Compose project")
        resources = config.resources or RuntimeResources()
        if refused := [name for name in ("os", "tpu") if getattr(resources, name) is not None]:
            raise ValueError(f"local Docker cannot provide {' or '.join(refused)}")
        if resources.gpu is not None and resources.gpu.type is not None:
            raise ValueError("local Docker cannot select GPUs by type")
        return run_project(
            ThisMachine(),
            config,
            nested=task.nested_sandbox,
            ports=() if config.compose else task.ports,
            variables=inherit_environment(),
        )
