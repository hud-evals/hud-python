from __future__ import annotations

import asyncio
import contextlib
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, cast, final

from pydantic import BaseModel, Field, ValidationError

from hud.types.runtime import SESSION_STATE_ROOT
from hud.types.trace import Observation
from hud.utils.futures import settle
from hud.utils.validation import validation_problems

from .streams import splice
from .wire import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    FrameTooLargeError,
    Hello,
    HudProtocolError,
    InvalidFrameError,
    Method,
    ObservationReply,
    Observe,
    Opened,
    TaskGrade,
    TaskSetup,
    TunnelOpen,
    error,
    read_frame,
    reply,
    send_frame,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Callable,
        Coroutine,
        Generator,
        Sequence,
    )
    from pathlib import PurePosixPath

    from hud.types.capability import Capability
    from hud.types.grade import Grade
    from hud.types.task import Setup

    from .file_tracker import ObservationCall, ObservationRecord

LOGGER = logging.getLogger("hud.environment.session")

current_session_id: ContextVar[str | None] = ContextVar("hud_current_session_id", default=None)


def session_state_dir() -> PurePosixPath:
    """The state directory of the session whose task code is running."""
    session_id = current_session_id.get()
    if session_id is None:
        raise RuntimeError("session_state_dir() names the current session only in task code")
    return SESSION_STATE_ROOT / session_id


@final
class Session:
    def __init__(self, engine: EngineServer, session_id: str) -> None:
        self.engine = engine
        self.session_id = session_id
        self._held: tuple[Setup, AsyncGenerator[Any, Any]] | None = None
        self._opened: set[tuple[str, str]] = set()
        self._dropped: set[tuple[str, str]] = set()

    @property
    def capabilities(self) -> Sequence[Capability]:
        return self._held[0].capabilities if self._held else self.engine.capabilities()

    async def setup(self, task_id: str, args: dict[str, Any]) -> Setup:
        """Set up ``task_id`` in place of the held task."""
        await self.cancel()
        self._opened.clear()
        self._dropped.clear()
        run = self.engine.run(task_id, args)
        with self._current():
            setup = await anext(run)
        self._held = (setup, run)
        return setup

    async def grade(self, answer: Any) -> Grade:
        held, self._held = self._held, None
        if held is None:
            raise HudProtocolError("no task in progress")
        _, run = held
        with self._current():
            try:
                return await run.asend(answer)
            finally:
                await run.aclose()

    async def observe(self, *, final: bool) -> list[Observation]:
        observed: list[Observation] = []
        for capability in self.capabilities:
            for name, schema in capability.observations.items():
                key = (capability.name, name)
                if key in self._dropped:
                    continue
                call = "open" if key not in self._opened else "close" if final else "poll"
                started_at = datetime.now(UTC)
                try:
                    source = self.engine.observer(capability.name, name)
                    records = await asyncio.to_thread(source, call)
                except (OSError, ValueError) as exc:
                    LOGGER.warning("observation %r of %r failed: %s", name, capability.name, exc)
                    self._dropped.add(key)
                    continue
                self._opened.add(key)
                observed.extend(
                    Observation(f"{name}.{record.name}", schema, record.payload, started_at)
                    for record in records
                )
        return observed

    async def cancel(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            with self._current():
                await held[1].aclose()

    @contextlib.contextmanager
    def _current(self) -> Generator[None]:
        token = current_session_id.set(self.session_id)
        try:
            yield
        finally:
            current_session_id.reset(token)


@final
class _Request(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


async def _read_request(reader: asyncio.StreamReader) -> _Request | None:
    frame = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    if frame is None:
        return None
    try:
        return _Request.model_validate(frame)
    except ValidationError as exc:
        raise InvalidFrameError(f"frame is not a request: {validation_problems(exc)}") from exc


def _params[Result: BaseModel](model: type[Result], request: _Request) -> Result:
    try:
        return model.model_validate(request.params)
    except ValidationError as exc:
        raise HudProtocolError(f"{request.method}: {validation_problems(exc)}") from exc


async def _send_error(writer: asyncio.StreamWriter, msg_id: int | str | None, message: str) -> None:
    try:
        await send_frame(
            writer, error(msg_id, -32000, message), max_bytes=CONTROL_FRAME_LIMIT_BYTES
        )
    except FrameTooLargeError as exc:
        await send_frame(writer, error(msg_id, -32000, str(exc)))


@final
class _Connection:
    def __init__(self, engine: EngineServer, writer: asyncio.StreamWriter) -> None:
        self.engine = engine
        self.writer = writer
        self.session: Session | None = None
        self._work: asyncio.Task[None] | None = None
        self._call: asyncio.Task[Setup | Grade] | None = None

    async def close(self) -> None:
        if (session := self.session) is None:
            return
        self.session = None
        if self.engine.sessions.get(session.session_id) is session:
            del self.engine.sessions[session.session_id]
        if (call := self._call) is not None:
            self._call = None
            call.cancel()
            await asyncio.wait((call,))
        await session.cancel()

    async def serve(self, first: _Request, reader: asyncio.StreamReader) -> None:
        next_frame: asyncio.Future[_Request | None] = asyncio.get_running_loop().create_future()
        next_frame.set_result(first)
        try:
            while True:
                waiting: set[asyncio.Future[Any]] = {next_frame}
                if self._work is not None:
                    waiting.add(self._work)
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if self._work is not None and self._work in done:
                    finished, self._work = self._work, None
                    finished.result()
                if next_frame not in done:
                    continue
                request = next_frame.result()
                if request is None:
                    return
                next_frame = asyncio.ensure_future(_read_request(reader))
                if self._work is not None:
                    if request.id is not None:
                        await _send_error(
                            self.writer,
                            request.id,
                            f"{request.method}: a task call is still running",
                        )
                elif request.method in (Method.TASKS_SETUP, Method.TASKS_GRADE, Method.OBSERVE):
                    self._work = asyncio.create_task(self._respond(request))
                else:
                    await self._respond(request)
        finally:
            next_frame.cancel()
            if (stopping := self._work) is not None:
                self._work = None
                stopping.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stopping

    async def _respond(self, request: _Request) -> None:
        try:
            result: BaseModel
            match request.method:
                case Method.HELLO:
                    run_id = _params(Hello, request).run_id
                    if self.session is None:
                        self.session = Session(self.engine, run_id)
                    elif run_id != self.session.session_id:
                        raise HudProtocolError(
                            f"hello: this connection serves run {self.session.session_id!r}, "
                            f"not {run_id!r}"
                        )
                    result = Opened()
                case Method.MANIFEST:
                    result = self.engine.manifest()
                case Method.TASKS_SETUP | Method.TASKS_GRADE:
                    if (session := self.session) is None:
                        raise HudProtocolError(f"{request.method}: send hello first")
                    call: Coroutine[Any, Any, Setup | Grade]
                    if request.method == Method.TASKS_SETUP:
                        params = _params(TaskSetup, request)
                        run_id = session.session_id
                        if self.engine.sessions.setdefault(run_id, session) is not session:
                            raise HudProtocolError(
                                f"tasks.setup: run {run_id!r} is set up on another connection"
                            )
                        call = session.setup(params.id, params.args)
                    else:
                        call = session.grade(_params(TaskGrade, request).answer)
                    self._call = running = asyncio.create_task(call)
                    result = await asyncio.shield(running)
                case Method.OBSERVE:
                    if (session := self.session) is None:
                        raise HudProtocolError(f"{request.method}: send hello first")
                    observe = _params(Observe, request)
                    result = ObservationReply(records=await session.observe(final=observe.final))
                case _:
                    raise HudProtocolError(f"method not found: {request.method}")
            if request.id is None:
                return
            try:
                await send_frame(
                    self.writer,
                    reply(request.id, result.model_dump(mode="json")),
                    max_bytes=OBSERVATION_FRAME_LIMIT_BYTES
                    if request.method == Method.OBSERVE
                    else CONTROL_FRAME_LIMIT_BYTES,
                )
            except FrameTooLargeError:
                if request.method == Method.TASKS_SETUP and self.session is not None:
                    await self.session.cancel()
                raise
        except HudProtocolError as exc:
            if request.id is not None:
                await _send_error(self.writer, request.id, exc.message)
        except Exception as exc:
            LOGGER.exception("error handling %s", request.method)
            if request.id is not None:
                await _send_error(self.writer, request.id, str(exc))


@final
class EngineServer:
    """Holds each run's session and serves it on the control channel."""

    def __init__(
        self,
        run: Callable[[str, dict[str, Any]], AsyncGenerator[Any, Any]],
        *,
        manifest: Callable[[], BaseModel],
        capabilities: Callable[[], Sequence[Capability]],
        observer: Callable[[str, str], Callable[[ObservationCall], list[ObservationRecord]]],
    ) -> None:
        self.run = run
        self.manifest = manifest
        self.capabilities = capabilities
        self.observer = observer
        self.sessions: dict[str, Session] = {}

    @contextlib.asynccontextmanager
    async def bind(self, host: str, port: int) -> AsyncGenerator[asyncio.Server]:
        """Accept control connections until the block exits."""
        handlers: set[asyncio.Task[None]] = set()

        async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            task = cast("asyncio.Task[None]", asyncio.current_task())
            handlers.add(task)
            task.add_done_callback(handlers.discard)
            try:
                first = await _read_request(reader)
                if first is None:
                    return
                if first.method == Method.TUNNEL_OPEN:
                    await self._stream(first, reader, writer)
                else:
                    connection = _Connection(self, writer)
                    try:
                        await connection.serve(first, reader)
                    finally:
                        await connection.close()
            except InvalidFrameError as exc:
                LOGGER.warning("rejecting control frame: %s", exc)
            except FrameTooLargeError as exc:
                await _send_error(writer, None, str(exc))
            finally:
                writer.close()
                with contextlib.suppress(OSError):
                    await writer.wait_closed()

        server = await asyncio.start_server(accept, host=host, port=port)
        try:
            yield server
        finally:
            server.close()
            for task in list(handlers):
                task.cancel()
            await settle(handlers)
            await server.wait_closed()

    async def _stream(
        self, request: _Request, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            tunnel = _params(TunnelOpen, request)
            name = tunnel.capability
            capabilities = self.capabilities()
            if tunnel.session_id is not None:
                if (session := self.sessions.get(tunnel.session_id)) is None:
                    raise ValueError(f"tunnel.open: unknown session {tunnel.session_id!r}")
                capabilities = session.capabilities
            capability = next((c for c in capabilities if c.name == name), None)
            if capability is None:
                raise ValueError(f"tunnel.open: unknown capability {name!r}")
            target = await asyncio.open_connection(*capability.address)
        except (HudProtocolError, ValueError, OSError) as exc:
            refusal = exc.message if isinstance(exc, HudProtocolError) else str(exc)
            LOGGER.warning("refusing capability stream: %s", refusal)
            if request.id is not None:
                await _send_error(writer, request.id, refusal)
            return
        try:
            if request.id is not None:
                await send_frame(writer, reply(request.id, {}), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            await splice((reader, writer), target)
        finally:
            target[1].close()
            with contextlib.suppress(OSError):
                await target[1].wait_closed()
