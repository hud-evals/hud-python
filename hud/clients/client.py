"""HudClient: JSON-RPC client for the HUD wire protocol."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlsplit, urlunsplit

from hud.capabilities.base import Capability, CapabilityClient
from hud.capabilities.mcp import MCPClient
from hud.capabilities.rfb import RFBClient
from hud.capabilities.ssh import SSHClient
from hud.clients.dial import dialer
from hud.environment.utils import (
    CONTROL_FRAME_LIMIT_BYTES,
    encode_frame,
    read_frame,
    send_frame,
    splice,
)
from hud.utils.deprecation import DeprecatedAttribute, warn_outside_hud

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from hud.capabilities.connection import Connection
    from hud.clients.dial import Streams
    from hud.runtime.core import Runtime

LOGGER = logging.getLogger("hud.clients")
_CONTROL_HEARTBEAT_INTERVAL_SECONDS = 120.0
_CONTROL_HEARTBEAT_TIMEOUT_SECONDS = 5.0
_ABANDON_REPLY_TIMEOUT_SECONDS = 2.0
_CAPABILITY_CONNECT_ATTEMPTS = 3
_CAPABILITY_CONNECT_BASE_DELAY_SECONDS = 0.25
# How long a client waits for a freshly provisioned env to serve when nothing sets a limit.
DEFAULT_READY_TIMEOUT = 240.0

ClientT = TypeVar("ClientT", bound=type[CapabilityClient])

_CLIENT_REGISTRY: dict[str, type[CapabilityClient]] = {}


def register_client(cls: ClientT) -> ClientT:
    """Make ``HudClient.open`` use ``cls`` for bindings whose protocol is ``cls.protocol``.

    Returns ``cls``, so it also works as a class decorator. Raises ``ValueError`` when
    another class is already registered for the protocol.
    """
    registered = _CLIENT_REGISTRY.setdefault(cls.protocol, cls)
    if registered is not cls:
        raise ValueError(
            f"protocol {cls.protocol!r} is already registered to "
            f"{registered.__module__}.{registered.__qualname__}; "
            f"cannot register {cls.__module__}.{cls.__qualname__}"
        )
    return cls


for _client in (SSHClient, RFBClient, MCPClient):
    register_client(_client)


async def _connect_capability(
    client_cls: type[CapabilityClient],
    capability: Capability,
) -> CapabilityClient:
    for attempt in range(_CAPABILITY_CONNECT_ATTEMPTS):
        try:
            return await client_cls.connect(capability)
        except ConnectionError:
            if attempt + 1 == _CAPABILITY_CONNECT_ATTEMPTS:
                raise
            await asyncio.sleep(_CAPABILITY_CONNECT_BASE_DELAY_SECONDS * 2**attempt)
    raise RuntimeError("capability connect attempts must be positive")


class HudProtocolError(RuntimeError):
    """A JSON-RPC error from the env, or a reply that breaks the protocol."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"hud rpc error {code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class Manifest:
    """Env welcome frame returned by ``HudClient.hello()``.

    ``bindings`` hold environment-native addresses. From outside the environment, use
    ``HudClient.binding`` or ``HudClient.open``, which route through the control channel.
    """

    session_id: str
    bindings: list[Capability]


_OPEN_CAPABILITY = (
    "declare a `Capability[XClient]` parameter on the agent's `__call__` and open it with "
    "`XClient.open(cap)` there"
)
_NO_CANCEL = "it has no replacement; closing the connection cancels the task there"


class HudClient:
    """JSON-RPC client for a served env's control channel.

    Prefer ``connect``, which yields a client with ``manifest`` set and closes it.
    """

    manifest = DeprecatedAttribute[Manifest | None](
        "use `async with client.setup(task_id, args) as setup:` and read `setup.capabilities` there"
    )
    connections = DeprecatedAttribute["tuple[Connection, ...]"]("it has no replacement")

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        dial: Callable[[], Awaitable[Streams]] | None = None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        # Opens connections for capability tunnels; without one, bindings pass through unrouted.
        self._dial = dial
        self._ids = itertools.count(1)
        self._call_lock = asyncio.Lock()
        self._closed = False
        self._manifest: Manifest | None = None
        self._connections: tuple[Connection, ...] = ()
        self._routes: dict[str, str] = {}
        self._opened: dict[str, CapabilityClient] = {}
        self._forwarders: list[asyncio.Server] = []
        self._tunnels: set[asyncio.Task[None]] = set()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        opened = list(self._opened.values())
        tunnels = list(self._tunnels)
        for cap_client in opened:
            with contextlib.suppress(Exception):
                await cap_client.close()
        self.abort()
        if tunnels:
            await asyncio.gather(*tunnels, return_exceptions=True)
        # No `bye`: a plain disconnect leaves the env's held session for a later
        # connection to grade; `grade` itself clears the session when it completes.
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()

    def abort(self) -> None:
        """Close the transport immediately without waiting for the peer."""
        for forwarder in self._forwarders:
            forwarder.close()
        for tunnel in list(self._tunnels):
            tunnel.cancel()
        self._writer.close()

    async def hello(self, session_id: str | None = None) -> Manifest:
        """Send ``hello``; cache and return the parsed ``Manifest``.

        ``session_id`` resumes that parked session, with its suspended task, instead
        of minting a fresh one.
        """
        params: dict[str, Any] = {}
        if session_id is not None:
            warn_outside_hud(
                "`HudClient.hello(session_id=...)`",
                "it has no replacement; a session closes with its connection there",
            )
            params["session_id"] = session_id
        result = await self._call("hello", params)
        self._connections = ()
        bindings = [Capability.from_manifest(binding) for binding in result["bindings"]]
        self._manifest = Manifest(session_id=result["session_id"], bindings=bindings)
        self._routes.clear()
        if self._dial is not None:
            dial = self._dial

            async def forward(
                capability: Capability,
                reader: asyncio.StreamReader,
                writer: asyncio.StreamWriter,
            ) -> None:
                task = asyncio.current_task()
                assert task is not None
                self._tunnels.add(task)
                try:
                    try:
                        up_reader, up_writer = await dial()
                    except OSError as exc:
                        LOGGER.warning("tunnel to the control channel failed: %s", exc)
                        writer.close()
                        return
                    await send_frame(
                        up_writer,
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tunnel.open",
                            "params": {"capability": capability.name},
                        },
                        max_bytes=CONTROL_FRAME_LIMIT_BYTES,
                    )
                    opened = await read_frame(up_reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
                    if opened is None or "error" in opened:
                        LOGGER.warning("tunnel.open %r refused: %s", capability.name, opened)
                        up_writer.close()
                        writer.close()
                        return
                    await splice((reader, writer), (up_reader, up_writer))
                finally:
                    self._tunnels.discard(task)

            for capability in bindings:
                forwarder = await asyncio.start_server(partial(forward, capability), "127.0.0.1", 0)
                self._forwarders.append(forwarder)
                local_port = forwarder.sockets[0].getsockname()[1]
                parts = urlsplit(capability.url)
                userinfo = f"{parts.username}@" if parts.username else ""
                self._routes[capability.name] = urlunsplit(
                    (
                        parts.scheme,
                        f"{userinfo}127.0.0.1:{local_port}",
                        parts.path,
                        parts.query,
                        parts.fragment,
                    )
                )
        return self._manifest

    async def bind(
        self, connections: Sequence[Connection], *, reply_timeout: float | None = None
    ) -> None:
        """Bind ``connections`` to this session in place of the ones it holds."""
        warn_outside_hud(
            "`HudClient.bind`",
            "a CLI agent passes its own `Connection` to `SSHClient.create_process(connections=)` "
            "there",
        )
        assert self._manifest is not None
        params: dict[str, Any] = {"session_id": self._manifest.session_id}
        if connections:
            params["connections"] = [connection.to_wire() for connection in connections]
        await self._call("hello", params, reply_timeout=reply_timeout)
        self._connections = tuple(connections)

    def binding(self, ref: str) -> Capability:
        """Find the capability matching ``ref`` (name, protocol family, or protocol).

        Returns the wire data, for when something else owns the connection. Raises
        ``KeyError`` when ``ref`` matches none or several.
        """
        warn_outside_hud("`HudClient.binding`", _OPEN_CAPABILITY)
        return self._binding(ref)

    def _binding(self, ref: str) -> Capability:
        if self._manifest is None:
            raise RuntimeError("call hello() before accessing bindings")
        matches = [
            capability
            for capability in self._manifest.bindings
            if ref
            in (
                capability.name,
                capability.protocol,
                capability.protocol.split("/", 1)[0],
            )
        ]
        if len(matches) == 1:
            capability = matches[0]
            if capability.name in self._routes:
                return replace(capability, url=self._routes[capability.name])
            return capability
        if len(matches) > 1:
            names = ", ".join(f"{c.name} ({c.protocol})" for c in matches)
            raise KeyError(f"ambiguous capability {ref!r}; matches: {names}")
        available = ", ".join(f"{c.name} ({c.protocol})" for c in self._manifest.bindings)
        raise KeyError(f"no capability {ref!r} (available: {available or '<none>'})")

    async def open(self, ref: str) -> CapabilityClient:
        """Open (and cache) a live ``CapabilityClient`` for ``ref``, resolved like ``binding``.

        This connection owns the client and closes it on ``close()``.
        """
        warn_outside_hud("`HudClient.open`", _OPEN_CAPABILITY)
        cap = self._binding(ref)
        cap_client = self._opened.get(cap.name)
        if cap_client is None:
            client_cls = _CLIENT_REGISTRY.get(cap.protocol)
            if client_cls is None:
                raise ValueError(
                    f"no client registered for protocol {cap.protocol!r}; "
                    f"use binding({ref!r}) for raw access",
                )
            cap_client = await _connect_capability(client_cls, cap)
            self._opened[cap.name] = cap_client
        return cap_client

    async def list_tasks(self) -> list[dict[str, Any]]:
        """The env's task manifest entries: ``id``, ``description``, the ``args`` schema,
        and ``input``/``returns`` schemas when declared."""
        result = await self._call("tasks.list", {})
        tasks = result.get("tasks") or []
        if not isinstance(tasks, list):
            raise HudProtocolError(-32603, "tasks.list: 'tasks' must be a list")
        return tasks

    async def start_task(
        self,
        task_id: str,
        args: dict[str, Any] | None = None,
        *,
        stage_solution: bool = False,
    ) -> dict[str, Any]:
        """Start a task; returns the first yield (``{"prompt": ...}``).

        ``stage_solution`` has the environment give the run an agent-owned ``/solution``
        for the oracle to stage its solution in.
        """
        warn_outside_hud("`HudClient.start_task`", "use `client.setup(task_id, args)` there")
        params: dict[str, Any] = {"id": task_id, "args": args or {}}
        if stage_solution:
            params["stage_solution"] = True
        return await self._call("tasks.start", params)

    async def grade(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send ``tasks.grade``; returns the evaluation dict (``{"score": ...}``)."""
        warn_outside_hud(
            "`HudClient.grade(payload)`",
            "use `client.grade(task_id, args, [Trace(content=...)])` there",
        )
        return await self._call("tasks.grade", payload)

    async def cancel(self) -> None:
        warn_outside_hud("`HudClient.cancel`", _NO_CANCEL)
        await self._call("tasks.cancel", {})

    async def abandon_task(self) -> None:
        """Cancel the task, even mid-call, wait briefly for its teardown, then abort."""
        warn_outside_hud("`HudClient.abandon_task`", _NO_CANCEL)
        frame = encode_frame(
            {"jsonrpc": "2.0", "id": next(self._ids), "method": "tasks.cancel", "params": {}},
            max_bytes=CONTROL_FRAME_LIMIT_BYTES,
        )
        try:
            with contextlib.suppress(Exception):
                async with asyncio.timeout(_ABANDON_REPLY_TIMEOUT_SECONDS):
                    self._writer.write(frame)
                    await self._writer.drain()
                    async with self._call_lock:
                        await read_frame(self._reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
        finally:
            self.abort()

    async def _call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        reply_timeout: float | None = None,
    ) -> dict[str, Any]:
        async with self._call_lock:
            msg_id = next(self._ids)
            frame = encode_frame(
                {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params},
                max_bytes=CONTROL_FRAME_LIMIT_BYTES,
            )
            try:
                async with asyncio.timeout(reply_timeout):
                    self._writer.write(frame)
                    await self._writer.drain()
                    reply = await read_frame(self._reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
                    if reply is None:
                        raise EOFError(f"env closed connection during {method!r}")
                    if reply.get("id") != msg_id:
                        self.abort()
                        if reply.get("id") is not None or "error" not in reply:
                            raise HudProtocolError(
                                -32603,
                                f"{method!r}: reply id did not match request",
                            )
                    if "error" in reply:
                        err = reply["error"]
                        raise HudProtocolError(
                            int(err.get("code", -32000)),
                            str(err.get("message", "")),
                        )
                    result = reply.get("result")
                    if not isinstance(result, dict):
                        raise HudProtocolError(-32603, f"{method!r}: result was not an object")
                    return result
            except HudProtocolError:
                raise
            except BaseException:
                self.abort()
                raise


async def _connect_ready(
    dial: Callable[[], Awaitable[Streams]],
    *,
    ready_timeout: float,
    interval: float = 0.5,
) -> HudClient:
    """Connect and complete ``hello``, retrying until the env is ready.

    A proxied port (``docker -p``, a port-forward) can accept before the env behind it
    serves, so a handshake EOF means not ready yet, like a refused connect.
    """
    loop = asyncio.get_event_loop()
    deadline = loop.time() + ready_timeout
    while True:
        try:
            reader, writer = await dial()
        except OSError:
            if loop.time() >= deadline:
                raise
            await asyncio.sleep(interval)
            continue

        client = HudClient(reader, writer, dial=dial)
        try:
            await client.hello()
        except asyncio.CancelledError:
            client.abort()
            raise
        except (EOFError, OSError):
            # No live env behind the accepted connection yet: EOF on the reply, or a
            # reset racing the hello write.
            await client.close()
            if loop.time() >= deadline:
                raise
            await asyncio.sleep(interval)
        except BaseException:
            # A real failure still closes the socket: an unclosed connection parks the
            # env's connection handler.
            await client.close()
            raise
        else:
            return client


def _runtime_ready_timeout(runtime: Runtime, default: float) -> float:
    raw = runtime.params.get("ready_timeout")
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError("runtime.params['ready_timeout'] must be a positive finite number")
    timeout = float(raw)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("runtime.params['ready_timeout'] must be a positive finite number")
    return timeout


@asynccontextmanager
async def connect(
    runtime: Runtime,
    *,
    ready_timeout: float | None = None,
) -> AsyncGenerator[HudClient]:
    """Connect a ``HudClient`` to a runtime's control channel, retrying until it answers.

    ``ready_timeout`` defaults to ``DEFAULT_READY_TIMEOUT``. The host's teardown stays
    with its provider. While open, a periodic heartbeat probes the transport; a
    transport failure cancels the body and raises that error.
    """
    if ready_timeout is None:
        ready_timeout = DEFAULT_READY_TIMEOUT
    else:
        warn_outside_hud(
            "`connect(runtime, ready_timeout=...)`",
            "use `Runtime(url, ready_timeout=...)` there",
            stacklevel=3,
        )
    client = await _connect_ready(
        dialer(runtime.url, runtime.params),
        ready_timeout=_runtime_ready_timeout(runtime, ready_timeout),
    )
    owner = asyncio.current_task()
    assert owner is not None
    heartbeat_error: Exception | None = None

    async def heartbeat() -> None:
        nonlocal heartbeat_error
        while True:
            await asyncio.sleep(_CONTROL_HEARTBEAT_INTERVAL_SECONDS)
            try:
                await client.bind(
                    client.connections, reply_timeout=_CONTROL_HEARTBEAT_TIMEOUT_SECONDS
                )
            except HudProtocolError as exc:
                LOGGER.warning("control heartbeat failed: %s", exc)
                return
            except Exception as exc:
                LOGGER.warning("control heartbeat failed: %s", exc)
                heartbeat_error = exc
                owner.cancel()
                return

    heartbeat_task = asyncio.create_task(heartbeat(), name="hud-control-heartbeat")
    try:
        try:
            yield client
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
            await client.close()
    except asyncio.CancelledError:
        if heartbeat_error is not None:
            raise heartbeat_error from None
        raise
