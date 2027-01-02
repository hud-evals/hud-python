from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from typing import TYPE_CHECKING, Any, Literal, cast, final

from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)

from hud.runtimes.serve import PORT_ANNOUNCEMENT
from hud.utils.exceptions import HudError
from hud.utils.futures import settle
from hud.utils.validation import validation_problems

from .session import Session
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
    from collections.abc import AsyncGenerator, Coroutine

    from hud.types.grade import Grade
    from hud.types.task import Setup
    from hud.types.trace import Failure

    from .env import Environment, TaskTemplate

LOGGER = logging.getLogger("hud.environment.server")


@final
class _Request(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


@final
class _TaskEntry(BaseModel):
    id: str
    description: str | None
    args: dict[str, Any]
    input: dict[str, Any] | None = None
    returns: dict[str, Any] | None = None


@final
class _CapabilityEntry(BaseModel):
    name: str
    protocol: str
    observations: dict[str, str]


@final
class _Manifest(BaseModel):
    tasks: list[_TaskEntry]
    capabilities: list[_CapabilityEntry]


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


async def _send_error(
    writer: asyncio.StreamWriter,
    msg_id: int | str | None,
    message: str,
    *,
    failure: Failure | None = None,
) -> None:
    try:
        await send_frame(
            writer,
            error(msg_id, -32000, message, failure=failure),
            max_bytes=CONTROL_FRAME_LIMIT_BYTES,
        )
    except FrameTooLargeError as exc:
        await send_frame(writer, error(msg_id, -32000, str(exc), failure=failure))


@final
class _Connection:
    def __init__(
        self, env: Environment, sessions: dict[str, Session], writer: asyncio.StreamWriter
    ) -> None:
        self.env = env
        self.sessions = sessions
        self.writer = writer
        self.session: Session | None = None
        self._work: asyncio.Task[None] | None = None
        self._call: asyncio.Task[Setup | Grade] | None = None

    async def close(self) -> None:
        if (session := self.session) is None:
            return
        self.session = None
        if self.sessions.get(session.session_id) is session:
            del self.sessions[session.session_id]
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
                        await self.env.open_session()
                        self.session = Session(self.env, run_id)
                    elif run_id != self.session.session_id:
                        raise HudProtocolError(
                            f"hello: this connection serves run {self.session.session_id!r}, "
                            f"not {run_id!r}"
                        )
                    result = Opened()
                case Method.MANIFEST:
                    result = _Manifest(
                        tasks=[_task_entry(task) for task in self.env.tasks.values()],
                        capabilities=[
                            _CapabilityEntry(
                                name=c.name, protocol=c.protocol, observations=c.observations
                            )
                            for c in self.env.capabilities
                        ],
                    )
                case Method.TASKS_SETUP | Method.TASKS_GRADE:
                    if (session := self.session) is None:
                        raise HudProtocolError(f"{request.method}: send hello first")
                    call: Coroutine[Any, Any, Setup | Grade]
                    if request.method == Method.TASKS_SETUP:
                        params = _params(TaskSetup, request)
                        run_id = session.session_id
                        if self.sessions.setdefault(run_id, session) is not session:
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
                await _send_error(self.writer, request.id, exc.message, failure=exc.failure)
        except Exception as exc:
            LOGGER.exception("error handling %s", request.method)
            if request.id is not None:
                failure = exc.failure if isinstance(exc, HudError) else None
                await _send_error(self.writer, request.id, str(exc), failure=failure)


def _task_entry(task: TaskTemplate[Any]) -> _TaskEntry:
    fields: dict[str, Any] = {}
    allow_additional = False
    for name, param in task.sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            allow_additional = True
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        annotation = Any if param.annotation is inspect.Parameter.empty else param.annotation
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (annotation, default)
    args = create_model("TaskArgs", **fields).model_json_schema()
    args.pop("title", None)
    args["additionalProperties"] = allow_additional
    declared = {
        key: TypeAdapter(typ).json_schema()
        for key, typ in (("input", task.input_type), ("returns", task.return_type))
        if typ is not None
    }
    return _TaskEntry(id=task.id, description=task.description, args=args, **declared)


async def _stream(
    env: Environment,
    sessions: dict[str, Session],
    request: _Request,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    try:
        tunnel = _params(TunnelOpen, request)
        name = tunnel.capability
        if tunnel.session_id is None:
            capability = env.capability(name)
        elif (session := sessions.get(tunnel.session_id)) is None:
            raise ValueError(f"tunnel.open: unknown session {tunnel.session_id!r}")
        else:
            capability = session.capability(name)
        target = await asyncio.open_connection(*capability.address)
    except (HudProtocolError, KeyError, ValueError, OSError) as exc:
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


@contextlib.asynccontextmanager
async def bind(
    env: Environment, host: str = "127.0.0.1", port: int = 0
) -> AsyncGenerator[asyncio.Server]:
    """Accept control connections for the started ``env`` until the block exits."""
    sessions: dict[str, Session] = {}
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
                await _stream(env, sessions, first, reader, writer)
            else:
                connection = _Connection(env, sessions, writer)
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
    sock = server.sockets[0].getsockname()
    LOGGER.info("env %r bound on %s:%s", env.name, sock[0], sock[1])
    try:
        yield server
    finally:
        server.close()
        for task in list(handlers):
            task.cancel()
        await settle(handlers)
        await server.wait_closed()


async def serve(env: Environment, host: str = "127.0.0.1", port: int = 0) -> None:
    """Start ``env``'s daemons and serve its control channel until cancelled."""
    async with env.serve(host=host, port=port) as bound:
        print(f"{PORT_ANNOUNCEMENT}{bound}", flush=True)  # noqa: T201
        await asyncio.Event().wait()
