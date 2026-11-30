"""HudClient: the HUD format's session over the control channel, the client side of ``server``."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from hud.capabilities.base import Capability
from hud.graders.base import Grade, grade_problems
from hud.runtime.dial import dialer
from hud.types import Observation
from hud.utils.time import now_iso

from .env import Setup
from .utils import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    HudProtocolError,
    encode_frame,
    read_frame,
    send_frame,
    splice,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from hud.environment.file_tracker import ObservationCall, WireRecord
    from hud.runtime.core import Runtime
    from hud.runtime.dial import Streams
    from hud.types import Trace

LOGGER = logging.getLogger("hud.environment.client")
_CONNECT_RETRY_SECONDS = 0.5
# How often a run's observations are polled while the agent works.
_OBSERVATION_POLL_SECONDS = 2.0
_HEARTBEAT_INTERVAL_SECONDS = 120.0
_HEARTBEAT_TIMEOUT_SECONDS = 5.0


def parse_grade(frame: dict[str, Any]) -> Grade:
    """A grade frame, a ``Grade`` as JSON, as a ``Grade``."""
    try:
        return Grade.model_validate(frame, by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"grade frame: {grade_problems(exc)}") from exc


def _run_setup(frame: dict[str, Any], environment: Sequence[Capability]) -> Setup:
    """The run's ``Setup`` from a ``tasks.start`` reply, at environment-native addresses:
    ``environment``'s capabilities with the run's replacing or joining them."""
    try:
        setup = Setup.model_validate(frame)
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"tasks.start: {exc}") from exc
    run = {capability.name: capability for capability in setup.capabilities}
    merged = [run.pop(capability.name, capability) for capability in environment]
    return Setup(setup.prompt, capabilities=[*merged, *run.values()])


class HudClient:
    """The session of a served environment: JSON-RPC over its control channel.

    Prefer ``connect``, which yields a client that has said ``hello`` and closes it.
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        dial: Callable[[], Awaitable[Streams]],
    ) -> None:
        self._reader = reader
        self._writer = writer
        # Opens connections for capability tunnels.
        self._dial = dial
        self._ids = itertools.count(1)
        self._call_lock = asyncio.Lock()
        self._closed = False
        self._session_id: str | None = None
        # The environment's capabilities at their environment-native addresses.
        self._bindings: list[Capability] = []
        self._forwarders: list[asyncio.Server] = []
        self._tunnels: set[asyncio.Task[None]] = set()
        # The task this session holds suspended, which ``grade`` resumes.
        self._task: str | None = None

    @property
    def session_id(self) -> str:
        """The environment's id for this session."""
        if self._session_id is None:
            raise RuntimeError("call hello() before accessing session_id")
        return self._session_id

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tunnels = list(self._tunnels)
        self.abort()
        if tunnels:
            await asyncio.gather(*tunnels, return_exceptions=True)
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()

    def abort(self) -> None:
        """Close the transport immediately without waiting for the peer."""
        self._cut_routes()
        self._writer.close()

    def _cut_routes(self) -> None:
        for forwarder in self._forwarders:
            forwarder.close()
        self._forwarders.clear()
        for tunnel in list(self._tunnels):
            tunnel.cancel()

    async def hello(self) -> None:
        """Open this connection's session, which closes with the connection."""
        result = await self._call("hello", {})
        self._session_id = result["session_id"]
        self._bindings = [Capability.from_manifest(binding) for binding in result["bindings"]]

    async def list_tasks(self) -> list[dict[str, Any]]:
        """The env's task manifest entries: ``id``, ``description``, the ``args`` schema,
        and ``input``/``returns`` schemas when declared."""
        result = await self._call("tasks.list", {})
        tasks = result.get("tasks") or []
        if not isinstance(tasks, list):
            raise HudProtocolError(-32603, "tasks.list: 'tasks' must be a list")
        return tasks

    @asynccontextmanager
    async def setup(
        self,
        task_id: str,
        args: dict[str, Any],
        *,
        observe: Callable[[Observation], None] | None = None,
    ) -> AsyncGenerator[Setup]:
        """Start ``task_id`` with ``args`` on this session (``tasks.start``) and yield the
        run's ``Setup``, its capabilities routed to this process; leaving the block cuts
        the routes, ending the agent's access.

        With ``observe``, every observation the environment's capabilities declare reports
        through it for the block: opened on entry, polled while the agent works, and closed
        once its access has ended.
        """
        setup = await self._start(task_id, args)
        async with contextlib.AsyncExitStack() as scope:
            if observe is not None:
                await scope.enter_async_context(_observing(self._observations(), observe))
            scope.callback(self._cut_routes)
            yield Setup(setup.prompt, capabilities=await self._route(setup.capabilities))

    def _observations(self) -> list[_Observation]:
        """The observations the environment's capabilities declare."""
        return [
            _TunnelObservation(self._tunnel, capability.name, name, schema)
            for capability in self._bindings
            for name, schema in capability.observations.items()
        ]

    async def _start(self, task_id: str, args: dict[str, Any]) -> Setup:
        # The environment drops its held task before this setup can fail.
        self._task = None
        frame = await self._call("tasks.start", {"id": task_id, "args": args})
        self._task = task_id
        return _run_setup(frame, self._bindings)

    async def _route(self, capabilities: Sequence[Capability]) -> list[Capability]:
        """``capabilities`` at local addresses that tunnel to them through this session."""
        routed: list[Capability] = []
        for capability in capabilities:
            forwarder = await asyncio.start_server(
                partial(self._forward, capability.name), "127.0.0.1", 0
            )
            self._forwarders.append(forwarder)
            local_port = forwarder.sockets[0].getsockname()[1]
            parts = urlsplit(capability.url)
            userinfo = f"{parts.username}@" if parts.username else ""
            local = (parts.scheme, f"{userinfo}127.0.0.1:{local_port}", *parts[2:])
            routed.append(replace(capability, url=urlunsplit(local)))
        return routed

    async def _forward(
        self, name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tunnels.add(task)
        try:
            try:
                upstream = await self._tunnel({"capability": name})
            except OSError as exc:
                LOGGER.warning("tunnel to capability %r failed: %s", name, exc)
                writer.close()
                return
            await splice((reader, writer), upstream)
        finally:
            self._tunnels.discard(task)

    async def _tunnel(self, params: dict[str, Any]) -> Streams:
        """A stream to what ``params`` names, through this session (``tunnel.open``)."""
        reader, writer = await self._dial()
        try:
            await send_frame(
                writer,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tunnel.open",
                    "params": {**params, "session_id": self.session_id},
                },
                max_bytes=CONTROL_FRAME_LIMIT_BYTES,
            )
            opened = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
        except BaseException:
            writer.close()
            raise
        if opened is None or "error" in opened:
            writer.close()
            raise ConnectionError(f"tunnel.open {params} refused: {opened}")
        return reader, writer

    async def grade(
        self, task_id: str, args: dict[str, Any], rollouts: Sequence[Trace]
    ) -> list[Grade]:
        """Grade ``rollouts`` with ``task_id`` (``tasks.grade``) on its answer.

        A HUD task grades one rollout. When this session does not hold ``task_id``, it starts
        the task first: a HUD task is graded through the run it started.
        """
        if len(rollouts) != 1:
            raise ValueError(f"a HUD task grades one rollout at a time, got {len(rollouts)}")
        if self._task != task_id:
            await self._start(task_id, args)
        self._task = None
        frame = await self._call("tasks.grade", {"answer": rollouts[0].content})
        return [parse_grade(frame)]

    async def ping(self, *, reply_timeout: float) -> None:
        """Re-send this session's ``hello`` to probe the connection."""
        await self._call("hello", {"session_id": self.session_id}, reply_timeout=reply_timeout)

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


@asynccontextmanager
async def connect(runtime: Runtime) -> AsyncGenerator[HudClient]:
    """Open a session on the environment ``runtime`` places.

    A served environment yields a ``HudClient`` over its control channel, whose session
    closes with the connection. Connecting retries
    until the environment answers ``hello``, for the runtime's ``ready_timeout``: a proxied
    port (``docker -p``, a port-forward) can accept before the environment behind it
    serves. While the session is open, a heartbeat probes the connection; a failure cancels
    the body and raises that error.
    """
    dial = dialer(runtime.url, runtime.headers)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + runtime.ready_timeout
    while True:
        try:
            reader, writer = await dial()
        except OSError:
            if loop.time() >= deadline:
                raise
            await asyncio.sleep(_CONNECT_RETRY_SECONDS)
            continue
        client = HudClient(reader, writer, dial=dial)
        try:
            await client.hello()
            break
        except asyncio.CancelledError:
            client.abort()
            raise
        except (EOFError, OSError):
            # No live env behind the accepted connection yet: EOF on the reply, or a
            # reset racing the hello write.
            await client.close()
            if loop.time() >= deadline:
                raise
            await asyncio.sleep(_CONNECT_RETRY_SECONDS)
        except BaseException:
            # A real failure still closes the socket, or the env's handler, and the
            # session this hello opened, stay open waiting on it.
            await client.close()
            raise

    owner = asyncio.current_task()
    assert owner is not None
    heartbeat_error: Exception | None = None

    async def heartbeat() -> None:
        nonlocal heartbeat_error
        while True:
            await asyncio.sleep(_HEARTBEAT_INTERVAL_SECONDS)
            try:
                await client.ping(reply_timeout=_HEARTBEAT_TIMEOUT_SECONDS)
            except HudProtocolError as exc:
                LOGGER.warning("control heartbeat failed: %s", exc)
                return
            except (OSError, EOFError) as exc:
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
            await asyncio.wait([heartbeat_task])
            await client.close()
            if not heartbeat_task.cancelled() and (failure := heartbeat_task.exception()):
                raise failure
    except asyncio.CancelledError:
        if heartbeat_error is not None:
            raise heartbeat_error from None
        raise


# What an observation call raises when the call, not the run, failed.
_OBSERVATION_ERRORS = (HudProtocolError, OSError, EOFError)


class _Record(BaseModel):
    """One record an observation reports: ``name`` suffixes the observation's span name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    payload: dict[str, Any]


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[_Record]


def _records(call: str, records: list[WireRecord]) -> list[_Record]:
    try:
        return _Reply.model_validate({"records": records}).records
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"observation {call!r}: {exc}") from exc


class _Observation(Protocol):
    """One observation a capability declares, as the session drives it."""

    @property
    def name(self) -> str: ...
    @property
    def schema(self) -> str: ...

    async def open(self) -> list[_Record]: ...
    async def poll(self) -> list[_Record]: ...
    async def close(self) -> list[_Record]: ...
    def abort(self) -> None:
        """Stop reading it without its final records."""


@dataclass(slots=True)
class _TunnelObservation:
    """An observation a capability declares, read over its side channel: a stream
    ``tunnel.open`` opens with the observation beside the capability, on which ``open``,
    ``poll`` and ``close`` each return its records."""

    # Opens a ``tunnel.open`` stream through the session.
    tunnel: Callable[[dict[str, Any]], Awaitable[Streams]]
    capability: str
    name: str
    schema: str
    streams: Streams | None = None
    ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))

    async def open(self) -> list[_Record]:
        self.streams = await self.tunnel({"capability": self.capability, "observation": self.name})
        return await self._call("open")

    async def poll(self) -> list[_Record]:
        return await self._call("poll")

    async def close(self) -> list[_Record]:
        try:
            return await self._call("close")
        finally:
            self.abort()

    def abort(self) -> None:
        if self.streams is not None:
            self.streams[1].close()

    async def _call(self, call: ObservationCall) -> list[_Record]:
        assert self.streams is not None
        reader, writer = self.streams
        await send_frame(
            writer, {"jsonrpc": "2.0", "id": next(self.ids), "method": call, "params": {}}
        )
        reply = await read_frame(reader, max_bytes=OBSERVATION_FRAME_LIMIT_BYTES)
        if reply is None:
            raise EOFError(f"observation {self.name!r} closed during {call!r}")
        if (failure := reply.get("error")) is not None:
            raise HudProtocolError(failure.get("code", -32000), str(failure.get("message", "")))
        result = reply.get("result")
        if not isinstance(result, dict):
            raise HudProtocolError(-32603, f"observation {call!r}: reply has no result")
        return _records(call, result.get("records"))


@asynccontextmanager
async def _observing(
    observations: Sequence[_Observation], observe: Callable[[Observation], None]
) -> AsyncGenerator[None]:
    """Report ``observations`` through ``observe`` for the block: opened on entry, polled
    while it runs, closed on exit. One whose call fails logs a warning and stops reporting;
    the run goes on."""

    async def report(
        observation: _Observation, call: Callable[[], Awaitable[list[_Record]]]
    ) -> bool:
        started_at = now_iso()
        try:
            records = await call()
        except _OBSERVATION_ERRORS as exc:
            LOGGER.warning("observation %r failed: %s", observation.name, exc)
            observation.abort()
            return False
        for record in records:
            name = f"{observation.name}.{record.name}"
            observe(Observation(name, observation.schema, record.payload, started_at))
        return True

    live = [
        observation for observation in observations if await report(observation, observation.open)
    ]
    stop = asyncio.Event()

    async def poll() -> None:
        while live and not stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=_OBSERVATION_POLL_SECONDS)
            if stop.is_set():
                return
            live[:] = [
                observation for observation in live if await report(observation, observation.poll)
            ]

    poller = asyncio.create_task(poll())
    try:
        yield
    finally:
        stop.set()
        await asyncio.gather(poller, return_exceptions=True)
        for observation in live:
            await report(observation, observation.close)
