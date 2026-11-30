"""HudClient: the HUD format's session over the control channel, the client side of ``server``."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from hud.capabilities.base import Capability
from hud.graders.base import Grade, grade_problems
from hud.runtime.dial import dialer
from hud.settings import settings
from hud.types import Observation, PromptMessage, TextContent
from hud.utils.time import now_iso

from .env import Setup
from .file_tracker import OBSERVATION, SCHEMA, closed, opened, polled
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

    from hud.environment.file_tracker import FileTrackingOp, ObservationCall, WireRecord
    from hud.runtime.core import Runtime
    from hud.runtime.dial import Streams
    from hud.types import Trace

LOGGER = logging.getLogger("hud.environment.client")
_LEGACY_FILE_TRACKING = "filetracking/1"
_CONNECT_RETRY_SECONDS = 0.5
_HEARTBEAT_INTERVAL_SECONDS = 120.0
_HEARTBEAT_TIMEOUT_SECONDS = 5.0


def _prompt_messages(item: Any) -> list[PromptMessage]:
    # A PromptMessage holds one content block, so a multi-block turn becomes one message
    # per block.
    if isinstance(item, PromptMessage):
        return [item]
    if not isinstance(item, dict):
        item = {"content": str(item)}
    raw_role = item.get("role")
    role: Literal["user", "assistant"] = "assistant" if raw_role == "assistant" else "user"
    content = item.get("content")
    if isinstance(content, str):
        return [
            PromptMessage(
                role=role,
                content=TextContent(type="text", text=content),
            )
        ]
    blocks = content if isinstance(content, list) else [content]
    return [
        PromptMessage.model_validate({**item, "role": role, "content": block}) for block in blocks
    ]


# Released env servers forward a dict yield with only the score checked; per field, how
# to spot a mistyped value that ``Grade`` validation would otherwise coerce.
_MISTYPED_GRADE_FIELDS: dict[str, Callable[[Any], bool]] = {
    "score": lambda v: isinstance(v, bool),
    "done": lambda v: not isinstance(v, bool),
    "isError": lambda v: not isinstance(v, bool),
    "content": lambda v: not isinstance(v, str | None),
    "info": lambda v: not isinstance(v, dict),
    "subscores": lambda v: not isinstance(v, list | None),
}


def parse_grade(frame: dict[str, Any]) -> Grade:
    """A ``tasks.grade`` frame as a ``Grade``; a mistyped field is a protocol error."""
    if "score" not in frame:
        raise HudProtocolError(
            -32603, f"tasks.grade: a grade frame needs a 'score', got keys {sorted(frame)}"
        )
    mistyped = [
        f"{name!r} is {frame[name]!r}"
        for name, is_mistyped in _MISTYPED_GRADE_FIELDS.items()
        if name in frame and is_mistyped(frame[name])
    ]
    if mistyped:
        raise HudProtocolError(
            -32603,
            f"tasks.grade: mistyped fields: {'; '.join(mistyped)}; yield a `hud.Grade` from "
            "the task so the frame is typed",
        )
    try:
        return Grade.model_validate(frame, by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"tasks.grade: {grade_problems(exc)}") from exc


class _ReleasedStart(BaseModel):
    """A ``tasks.start`` frame from an image built before ``Setup``: the template's first
    yield, a frame dict or a bare prompt wrapped as one."""

    prompt: Any = None
    # Capability name -> params the run adds, such as a robot slot token.
    bindings: dict[str, dict[str, Any]] | None = None
    # Dropped: the platform finds staged data files by content.
    data_files: Any = None


def _run_setup(frame: dict[str, Any], environment: Sequence[Capability]) -> Setup:
    """The run's ``Setup`` from a ``tasks.start`` frame, at environment-native addresses:
    ``environment``'s capabilities with the run's replacing or joining them."""
    try:
        if "prompt" not in frame:
            payload = frame.get("setup")
            if not isinstance(payload, dict) or set(payload) - {"prompt", "capabilities"}:
                raise HudProtocolError(
                    -32603, f"tasks.start: expected a setup frame, got keys {sorted(frame)}"
                )
            setup = Setup.model_validate(payload)
            run = {capability.name: capability for capability in setup.capabilities}
            merged = [run.pop(capability.name, capability) for capability in environment]
            return Setup(setup.prompt, capabilities=[*merged, *run.values()])
        if unread := sorted(set(frame) - set(_ReleasedStart.model_fields)):
            raise HudProtocolError(
                -32603,
                f"tasks.start: frame keys {unread} are not part of a start frame; rebuild the "
                "environment on this SDK and yield a `hud.Setup`",
            )
        released = _ReleasedStart.model_validate(frame)
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"tasks.start: {exc}") from exc
    raw = released.prompt
    prompt = (
        _prompt_messages({"content": raw or ""})
        if raw is None or isinstance(raw, str)
        else [message for item in raw for message in _prompt_messages(item)]
        if isinstance(raw, list)
        else _prompt_messages(raw)
    )
    bindings = released.bindings or {}
    if unknown := sorted(set(bindings) - {capability.name for capability in environment}):
        raise HudProtocolError(-32603, f"tasks.start: binds unknown capabilities {unknown}")
    return Setup(
        prompt,
        capabilities=[
            replace(capability, params={**capability.params, **bindings[capability.name]})
            if capability.name in bindings
            else capability
            for capability in environment
        ],
    )


class HudClient:
    """The session of a served environment: JSON-RPC over its control channel.

    Prefer ``connect``, which yields a client that has said ``hello`` and closes it.
    """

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
        self._session_id: str | None = None
        # The environment's capabilities at their environment-native addresses.
        self._bindings: list[Capability] = []
        self._legacy_files: _LegacyFileTracking | None = None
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
        if self._legacy_files is not None:
            self._legacy_files.close()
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
        bindings = [Capability.from_manifest(binding) for binding in result["bindings"]]
        legacy = [b for b in bindings if b.protocol == _LEGACY_FILE_TRACKING]
        if legacy:
            bindings = [b for b in bindings if b.protocol != _LEGACY_FILE_TRACKING]
            if self._legacy_files is None:
                self._legacy_files = _LegacyFileTracking(legacy[0], self._dial)
        self._session_id = result["session_id"]
        self._bindings = bindings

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
        """The observations the environment declared, an image built on a released SDK's
        ``filetracking/1`` among them."""
        declared: list[_Observation] = [
            _TunnelObservation(self._tunnel, capability.name, name, schema)
            for capability in self._bindings
            for name, schema in capability.observations.items()
        ]
        if self._legacy_files is not None:
            declared.append(_LegacyObservation(self._legacy_files))
        return declared

    async def _start(self, task_id: str, args: dict[str, Any]) -> Setup:
        # The environment drops its held task before this setup can fail.
        self._task = None
        frame = await self._call("tasks.start", {"id": task_id, "args": args})
        self._task = task_id
        return _run_setup(frame, self._bindings)

    async def _route(self, capabilities: Sequence[Capability]) -> list[Capability]:
        """``capabilities`` at local addresses that tunnel to them through this session."""
        if self._dial is None:
            return list(capabilities)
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
        assert self._dial is not None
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
        assert self._dial is not None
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


@dataclass(frozen=True, slots=True)
class _LegacyObservation:
    """The ``filetracking`` observation of an image that publishes ``filetracking/1``."""

    tracking: _LegacyFileTracking
    name: str = OBSERVATION
    schema: str = SCHEMA

    async def open(self) -> list[_Record]:
        setup, snapshot = await self.tracking.call("setup"), await self.tracking.call("snapshot")
        return _records("open", opened(setup, snapshot))

    async def poll(self) -> list[_Record]:
        return _records("poll", polled(await self.tracking.call("diff")))

    async def close(self) -> list[_Record]:
        return _records("close", closed(await self.tracking.call("flush")))

    def abort(self) -> None:
        """The session owns the legacy stream and closes it with itself."""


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
                await asyncio.wait_for(stop.wait(), timeout=settings.file_tracking_interval)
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


class _LegacyFileTracking:
    """``files`` against images that publish ``filetracking/1`` instead of serving ``files.*``.

    Dialed over a private tunnel, so cutting the agent's routes leaves it up. Remove once
    images built before the control channel served ``files.*`` are rebuilt.
    """

    def __init__(
        self, capability: Capability, dial: Callable[[], Awaitable[Streams]] | None
    ) -> None:
        self._capability = capability
        self._dial = dial
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()
        self._stream: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None

    async def call(self, op: FileTrackingOp) -> dict[str, Any]:
        method: str = op
        if op == "setup" and self._capability.params.get("setup_diff") is not True:
            method = "advance"
        async with self._lock:
            reader, writer = self._stream or await self._open()
            await send_frame(
                writer, {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": {}}
            )
            reply = await read_frame(reader, max_bytes=OBSERVATION_FRAME_LIMIT_BYTES)
        if reply is None:
            raise EOFError(f"file tracking closed during {method!r}")
        if "error" in reply:
            raise HudProtocolError(-32000, str(reply["error"].get("message", "")))
        # Servers that cannot report setup changes only advance past them.
        return {} if method == "advance" else reply["result"]

    async def _open(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._dial is None:
            parts = urlsplit(self._capability.url)
            assert parts.hostname is not None and parts.port is not None
            stream = await asyncio.open_connection(parts.hostname, parts.port)
        else:
            stream = await self._dial()
            await send_frame(
                stream[1],
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tunnel.open",
                    "params": {"capability": self._capability.name},
                },
                max_bytes=CONTROL_FRAME_LIMIT_BYTES,
            )
            opened = await read_frame(stream[0], max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            if opened is None or "error" in opened:
                stream[1].close()
                raise ConnectionError(f"file tracking tunnel refused: {opened}")
        self._stream = stream
        return stream

    def close(self) -> None:
        if self._stream is not None:
            self._stream[1].close()
            self._stream = None
