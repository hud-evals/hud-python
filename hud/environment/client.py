from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast, final
from urllib.parse import urlsplit, urlunsplit

from pydantic import AnyUrl

from hud.types.grade import Grade
from hud.types.runtime import RuntimeLimits
from hud.types.task import Setup
from hud.utils.futures import settle

from .streams import splice
from .wire import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    Hello,
    HudProtocolError,
    Method,
    ObservationReply,
    Observe,
    Opened,
    SetupReply,
    TaskGrade,
    TaskSetup,
    TunnelOpen,
    call,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from pydantic import BaseModel

    from hud.types.capability import Capability
    from hud.types.runtime import Streams
    from hud.types.trace import Observation

LOGGER = logging.getLogger("hud.environment.client")


@dataclass(frozen=True, slots=True)
class Served:
    """Where an environment is served: the name a trace shows, and how to reach it."""

    name: str
    dial: Callable[[], Awaitable[Streams]]
    limits: RuntimeLimits | None = None


@final
class HudClient:
    """A served environment's session over its control channel; open one with ``connect``."""

    def __init__(
        self, streams: Streams, run_id: str, *, dial: Callable[[], Awaitable[Streams]]
    ) -> None:
        self._streams = streams
        self._run_id = run_id
        self._dial = dial
        self._ids = itertools.count(2)
        self._call_lock = asyncio.Lock()
        self._closed = False
        self._forwarders: list[asyncio.Server] = []
        self._tunnels: set[asyncio.Task[None]] = set()
        self._task: tuple[str, dict[str, Any]] | None = None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tunnels = list(self._tunnels)
        self._cut_routes()
        await settle(tunnels)
        _, writer = self._streams
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    def _cut_routes(self) -> None:
        for forwarder in self._forwarders:
            forwarder.close()
        self._forwarders.clear()
        for tunnel in list(self._tunnels):
            tunnel.cancel()

    @asynccontextmanager
    async def setup(
        self,
        task_id: str,
        args: dict[str, Any],
        *,
        observe: Callable[[Observation], None] | None = None,
    ) -> AsyncGenerator[Setup]:
        """Set up the template ``task_id``; yields its prompt and routed capabilities."""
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
                parts = urlsplit(str(capability.url))
                userinfo = f"{parts.username}@" if parts.username else ""
                local = (parts.scheme, f"{userinfo}127.0.0.1:{local_port}", *parts[2:])
                routed.append(capability.model_copy(update={"url": AnyUrl(urlunsplit(local))}))
            yield Setup(setup.prompt, capabilities=routed)

    @asynccontextmanager
    async def _observing(self, observe: Callable[[Observation], None]) -> AsyncGenerator[None]:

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

    async def _set_up(self, task_id: str, args: dict[str, Any]) -> SetupReply:
        self._task = None
        setup = await self._call(Method.TASKS_SETUP, TaskSetup(id=task_id, args=args), SetupReply)
        self._task = (task_id, args)
        return setup

    async def _forward(
        self, name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = cast("asyncio.Task[None]", asyncio.current_task())
        self._tunnels.add(task)
        try:
            try:
                upstream, _ = await _open(
                    self._dial,
                    Method.TUNNEL_OPEN,
                    TunnelOpen(capability=name, session_id=self._run_id),
                    Opened,
                )
            except (HudProtocolError, OSError, EOFError, RuntimeError) as exc:
                LOGGER.warning("tunnel to capability %r failed: %s", name, exc)
                writer.close()
                return
            await splice((reader, writer), upstream)
        finally:
            self._tunnels.discard(task)

    async def grade(self, task_id: str, args: dict[str, Any], answer: str | None) -> Grade:
        """Grade ``answer``, setting the template up first unless this session holds it."""
        if self._task != (task_id, args):
            await self._set_up(task_id, args)
        self._task = None
        return await self._call(Method.TASKS_GRADE, TaskGrade(answer=answer), Grade)

    async def ping(self, *, reply_timeout: float) -> None:
        await self._call(
            Method.HELLO, Hello(run_id=self._run_id), Opened, reply_timeout=reply_timeout
        )

    async def _call[Result: BaseModel](
        self,
        method: Method,
        params: BaseModel,
        result: type[Result],
        *,
        reply_timeout: float | None = None,
        max_bytes: int = CONTROL_FRAME_LIMIT_BYTES,
    ) -> Result:
        async with self._call_lock:
            try:
                async with asyncio.timeout(reply_timeout):
                    return await call(
                        self._streams,
                        method,
                        params,
                        result,
                        msg_id=next(self._ids),
                        max_bytes=max_bytes,
                    )
            except HudProtocolError:
                raise
            except BaseException:
                self._cut_routes()
                self._streams[1].close()
                raise


async def _open[Result: BaseModel](
    dial: Callable[[], Awaitable[Streams]],
    method: Method,
    params: BaseModel,
    result: type[Result],
) -> tuple[Streams, Result]:
    streams = await dial()
    try:
        return streams, await call(
            streams, method, params, result, msg_id=1, max_bytes=CONTROL_FRAME_LIMIT_BYTES
        )
    except BaseException:
        streams[1].close()
        raise


@asynccontextmanager
async def connect(served: Served, run_id: str) -> AsyncGenerator[HudClient]:
    """Open the session of the run ``run_id`` on the environment ``served`` reaches."""
    startup_timeout = (served.limits or RuntimeLimits()).startup_timeout_s
    unanswered: Exception | None = None
    try:
        async with asyncio.timeout(startup_timeout):
            while True:
                try:
                    streams, _ = await _open(
                        served.dial, Method.HELLO, Hello(run_id=run_id), Opened
                    )
                    break
                except (EOFError, OSError) as exc:
                    unanswered = exc
                    await asyncio.sleep(0.5)
    except TimeoutError:
        raise TimeoutError(
            f"{served.name} did not serve an environment within {startup_timeout}s"
        ) from unanswered
    client = HudClient(streams, run_id, dial=served.dial)

    owner = cast("asyncio.Task[Any]", asyncio.current_task())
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
