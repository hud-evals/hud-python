"""HudClient: the HUD format's session over the control channel, the client side of ``server``."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, final
from urllib.parse import urlsplit, urlunsplit

from hud.graders.base import Grade
from hud.runtime.dial import dialer
from hud.types import Observation
from hud.utils.futures import settle
from hud.utils.time import now_iso

from .env import Setup
from .streams import splice
from .wire import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    HelloResult,
    HudProtocolError,
    Method,
    ObservationReply,
    TaskGrade,
    TaskStart,
    TunnelOpen,
    TunnelOpened,
    call,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from pydantic import BaseModel

    from hud.capabilities.base import Capability
    from hud.runtime.core import Runtime
    from hud.runtime.dial import Streams
    from hud.types import Trace

    from .wire import ObservationCall, Result

LOGGER = logging.getLogger("hud.environment.client")


@final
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
        await settle(tunnels)
        self._writer.close()
        with contextlib.suppress(OSError):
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
        hello = await self._call(Method.HELLO, None, HelloResult)
        self._session_id = hello.session_id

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

        With ``observe``, every observation the run's capabilities declare reports through
        it for the block: opened on entry, polled while the agent works, and closed
        once its access has ended.
        """
        setup = await self._start(task_id, args)
        async with contextlib.AsyncExitStack() as scope:
            if observe is not None:
                await scope.enter_async_context(self._observing(setup.capabilities, observe))
            scope.callback(self._cut_routes)
            # Each capability at a local address that tunnels to it through this session.
            routed: list[Capability] = []
            for capability in setup.capabilities:
                forwarder = await asyncio.start_server(
                    partial(self._forward, capability.name), "127.0.0.1", 0
                )
                self._forwarders.append(forwarder)
                local_port = forwarder.sockets[0].getsockname()[1]
                parts = urlsplit(capability.url)
                userinfo = f"{parts.username}@" if parts.username else ""
                local = (parts.scheme, f"{userinfo}127.0.0.1:{local_port}", *parts[2:])
                routed.append(replace(capability, url=urlunsplit(local)))
            yield Setup(setup.prompt, capabilities=routed)

    @asynccontextmanager
    async def _observing(
        self, capabilities: Sequence[Capability], observe: Callable[[Observation], None]
    ) -> AsyncGenerator[None]:
        """Report every observation ``capabilities`` declare through ``observe`` for the
        block, each over its own ``tunnel.open`` stream: ``open`` on entry, ``poll`` every
        2 s while the block runs, ``close`` on exit. One whose call fails logs a warning and
        stops reporting; the run goes on."""
        # (capability, observation, record schema), and the stream each one opened.
        declared = [
            (capability.name, name, schema)
            for capability in capabilities
            for name, schema in capability.observations.items()
        ]
        streams: dict[tuple[str, str, str], Streams] = {}
        ids = itertools.count(1)

        async def report(observation: tuple[str, str, str], step: ObservationCall) -> bool:
            capability, name, schema = observation
            started_at = now_iso()
            try:
                if step == "open":
                    streams[observation] = await self._tunnel(
                        TunnelOpen(capability=capability, observation=name)
                    )
                reply = await call(
                    streams[observation],
                    step,
                    None,
                    ObservationReply,
                    msg_id=next(ids),
                    max_bytes=OBSERVATION_FRAME_LIMIT_BYTES,
                )
            except (HudProtocolError, OSError, EOFError) as exc:
                LOGGER.warning("observation %r failed: %s", name, exc)
                if (failed := streams.pop(observation, None)) is not None:
                    failed[1].close()
                return False
            for record in reply.records:
                observe(Observation(f"{name}.{record.name}", schema, record.payload, started_at))
            return True

        live = [observation for observation in declared if await report(observation, "open")]
        stop = asyncio.Event()

        async def poll() -> None:
            while live and not stop.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=2.0)
                if stop.is_set():
                    return
                live[:] = [observation for observation in live if await report(observation, "poll")]

        poller = asyncio.create_task(poll())
        try:
            yield
        finally:
            stop.set()
            await settle([poller])
            for observation in live:
                await report(observation, "close")
                if (stream := streams.pop(observation, None)) is not None:
                    stream[1].close()

    async def _start(self, task_id: str, args: dict[str, Any]) -> Setup:
        """Start ``task_id``: the run's ``Setup``, every capability it holds at its
        environment-native address."""
        # The environment drops its held task before this setup can fail.
        self._task = None
        setup = await self._call(Method.TASKS_START, TaskStart(id=task_id, args=args), Setup)
        self._task = task_id
        return setup

    async def _forward(
        self, name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tunnels.add(task)
        try:
            try:
                upstream = await self._tunnel(TunnelOpen(capability=name))
            except (OSError, EOFError, HudProtocolError) as exc:
                LOGGER.warning("tunnel to capability %r failed: %s", name, exc)
                writer.close()
                return
            await splice((reader, writer), upstream)
        finally:
            self._tunnels.discard(task)

    async def _tunnel(self, tunnel: TunnelOpen) -> Streams:
        """A stream to what ``tunnel`` names, through this session (``tunnel.open``)."""
        reader, writer = await self._dial()
        try:
            await call(
                (reader, writer),
                Method.TUNNEL_OPEN,
                tunnel.model_copy(update={"session_id": self.session_id}),
                TunnelOpened,
                msg_id=1,
                max_bytes=CONTROL_FRAME_LIMIT_BYTES,
            )
        except BaseException:
            writer.close()
            raise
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
        return [await self._call(Method.TASKS_GRADE, TaskGrade(answer=rollouts[0].content), Grade)]

    async def ping(self, *, reply_timeout: float) -> None:
        """Re-send ``hello``, which names the session the connection already opened, to probe
        the connection."""
        await self._call(Method.HELLO, None, HelloResult, reply_timeout=reply_timeout)

    async def _call(
        self,
        method: Method,
        params: BaseModel | None,
        result: type[Result],
        *,
        reply_timeout: float | None = None,
    ) -> Result:
        async with self._call_lock:
            try:
                async with asyncio.timeout(reply_timeout):
                    return await call(
                        (self._reader, self._writer),
                        method,
                        params,
                        result,
                        msg_id=next(self._ids),
                        max_bytes=CONTROL_FRAME_LIMIT_BYTES,
                    )
            except HudProtocolError:
                raise
            except BaseException:
                self.abort()
                raise


@asynccontextmanager
async def connect(runtime: Runtime) -> AsyncGenerator[HudClient]:
    """Open a session on the environment ``runtime`` places.

    A served environment yields a ``HudClient`` over its control channel, whose session
    closes with the connection. Connecting retries until the environment
    answers ``hello``, for the runtime's ``ready_timeout``: a proxied port (``docker -p``, a
    port-forward) can accept before the environment behind it serves. While the session is
    open, a heartbeat probes the connection; a failure cancels the body and raises that
    error.
    """
    dial = dialer(runtime.url, runtime.headers)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + runtime.ready_timeout
    while True:
        try:
            reader, writer = await dial()
            client = HudClient(reader, writer, dial=dial)
            try:
                await client.hello()
            except asyncio.CancelledError:
                client.abort()
                raise
            except BaseException:
                # A failed hello closes the socket, or the env's handler, and the session the
                # hello opened, stay open waiting on it.
                await client.close()
                raise
            break
        except (EOFError, OSError):
            # Nothing serving yet: a refused dial, EOF on the hello reply, or a reset racing
            # the hello write.
            if loop.time() >= deadline:
                raise
            await asyncio.sleep(0.5)

    owner = asyncio.current_task()
    assert owner is not None
    heartbeat_error: Exception | None = None

    async def heartbeat() -> None:
        nonlocal heartbeat_error
        while True:
            # Every two minutes, each probe answered within 5 s.
            await asyncio.sleep(120.0)
            try:
                await client.ping(reply_timeout=5.0)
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
