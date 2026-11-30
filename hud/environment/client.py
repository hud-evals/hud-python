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
from hud.utils.futures import settle

from .env import Setup
from .streams import splice
from .wire import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    HelloResult,
    HudProtocolError,
    Method,
    ObservationReply,
    Observe,
    TaskGrade,
    TaskSetup,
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
    from hud.types import Observation, Trace

    from .wire import Result

LOGGER = logging.getLogger("hud.environment.client")


@final
class HudClient:
    """A served environment's session over its control channel; open one with ``connect``."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        dial: Callable[[], Awaitable[Streams]],
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._dial = dial
        self._ids = itertools.count(1)
        self._call_lock = asyncio.Lock()
        self._closed = False
        self._session_id: str | None = None
        self._forwarders: list[asyncio.Server] = []
        self._tunnels: set[asyncio.Task[None]] = set()
        # The task, with its args, this session holds suspended, which ``grade`` resumes.
        self._task: tuple[str, dict[str, Any]] | None = None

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
        """Set ``task_id`` up and yield its ``Setup``, capabilities routed here for the block.

        With ``observe``, the run's observations report through it for the block.
        """
        setup = await self._set_up(task_id, args)
        async with contextlib.AsyncExitStack() as scope:
            if observe is not None and any(c.observations for c in setup.capabilities):
                await scope.enter_async_context(self._observing(observe))
            scope.callback(self._cut_routes)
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
    async def _observing(self, observe: Callable[[Observation], None]) -> AsyncGenerator[None]:
        """Report the run's observations through ``observe`` for the block."""

        async def report(*, final: bool) -> bool:
            try:
                reply = await self._call(
                    Method.OBSERVE,
                    Observe(final=final),
                    ObservationReply,
                    max_bytes=OBSERVATION_FRAME_LIMIT_BYTES,
                )
            except (HudProtocolError, OSError, EOFError) as exc:
                LOGGER.warning("observing the run failed: %s", exc)
                return False
            for record in reply.records:
                observe(record)
            return True

        live = await report(final=False)
        stop = asyncio.Event()

        async def poll() -> None:
            nonlocal live
            while live and not stop.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=2.0)
                if not stop.is_set():
                    live = await report(final=False)

        poller = asyncio.create_task(poll())
        try:
            yield
        finally:
            stop.set()
            await settle([poller])
            if live:
                await report(final=True)

    async def _set_up(self, task_id: str, args: dict[str, Any]) -> Setup:
        """Set ``task_id`` up and return its ``Setup`` at environment-native addresses."""
        # The environment drops its held task before this setup can fail.
        self._task = None
        setup = await self._call(Method.TASKS_SETUP, TaskSetup(id=task_id, args=args), Setup)
        self._task = (task_id, args)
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
        """Grade one rollout with ``task_id``, setting it up first unless this session holds it."""
        if len(rollouts) != 1:
            raise ValueError(f"a HUD task grades one rollout at a time, got {len(rollouts)}")
        if self._task != (task_id, args):
            await self._set_up(task_id, args)
        self._task = None
        return [await self._call(Method.TASKS_GRADE, TaskGrade(answer=rollouts[0].content), Grade)]

    async def ping(self, *, reply_timeout: float) -> None:
        """Probe the connection by re-sending ``hello``."""
        await self._call(Method.HELLO, None, HelloResult, reply_timeout=reply_timeout)

    async def _call(
        self,
        method: Method,
        params: BaseModel | None,
        result: type[Result],
        *,
        reply_timeout: float | None = None,
        max_bytes: int = CONTROL_FRAME_LIMIT_BYTES,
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
                        max_bytes=max_bytes,
                    )
            except HudProtocolError:
                raise
            except BaseException:
                self.abort()
                raise


@asynccontextmanager
async def connect(runtime: Runtime) -> AsyncGenerator[HudClient]:
    """Open a session on the environment ``runtime`` places.

    Retries until the environment answers ``hello``, up to ``runtime.ready_timeout``. A failed
    heartbeat cancels the body and raises its error.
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
