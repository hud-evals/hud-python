"""The control-channel server for an Environment (``python -m hud.environment.server``)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import logging
from typing import TYPE_CHECKING, Any, Literal, cast, final, get_args
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model

from hud.capabilities.base import Capability
from hud.environment import load_environment
from hud.graders.base import grade_problems
from hud.utils.futures import settle
from hud.utils.process import run_until_terminated

from .session import Session
from .streams import splice
from .wire import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    FrameTooLargeError,
    HelloResult,
    HudProtocolError,
    InvalidFrameError,
    Method,
    ObservationCall,
    ObservationReply,
    Result,
    TaskGrade,
    TaskStart,
    TunnelOpen,
    error,
    read_frame,
    reply,
    send_frame,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine

    from hud.graders.base import Grade
    from hud.runtime.dial import Streams

    from .env import Environment, Setup, TaskTemplate
    from .file_tracker import FileTracker

LOGGER = logging.getLogger("hud.environment.server")


# Line a serving process prints once its control channel is bound; runtimes that
# spawn the server read it from stdout.
PORT_ANNOUNCEMENT = "HUD_SERVE_PORT="

# The port a served environment's control channel listens on unless told otherwise.
DEFAULT_PORT = 8765


def default_serve_command(port: int = DEFAULT_PORT) -> str:
    """The shell command a runtime starts an image's ``env.py`` with when given none.

    A project venv in the working directory comes first on ``PATH``, so it serves both
    an image that installs into ``.venv`` (as ``hud init`` scaffolds) and one that
    installs onto ``PATH``.
    """
    return f'PATH="$PWD/.venv/bin:$PATH" hud serve env.py --host 0.0.0.0 --port {port}'


@final
class _ControlChannel:
    """The open sessions of one bound server, by id.

    A connection's first ``hello`` opens a session, which lives as long as that
    connection: when it ends, even mid-call, the session closes, cancelling its task and
    releasing its capabilities.
    """

    def __init__(self, env: Environment) -> None:
        self.env = env
        self._open: dict[str, Session] = {}
        # The task start or grade each session is running.
        self.running: dict[str, asyncio.Task[Setup | Grade]] = {}

    async def open_session(self) -> Session:
        """A new session, its workspaces' sandboxes already started, so its first command
        does not pay for starting one inside its own timeout."""
        await self.env.open_session()
        session = Session(self.env)
        self._open[session.session_id] = session
        return session

    def session(self, session_id: str) -> Session | None:
        """The open session ``session_id``, if any."""
        return self._open.get(session_id)

    async def close_session(self, session: Session) -> None:
        del self._open[session.session_id]
        await self.stop_call(session)
        await session.cancel()

    async def stop_call(self, session: Session) -> None:
        """Cancel the task start or grade ``session`` is running, if any."""
        if (call := self.running.pop(session.session_id, None)) is not None:
            call.cancel()
            await asyncio.wait((call,))

    async def close(self) -> None:
        """Close every open session (server shutdown)."""
        for session in list(self._open.values()):
            await self.close_session(session)


@final
class _Request(BaseModel):
    """A JSON-RPC request; one without an ``id`` is a notification, which gets no reply."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


@final
class _TaskEntry(BaseModel):
    """One task in the ``tasks.list`` reply: ``args`` is the JSON Schema the platform
    validates a stored task's arguments against; ``input`` and ``returns`` are set only when
    the task declares the agent's types."""

    id: str
    description: str | None
    args: dict[str, Any]
    input: dict[str, Any] | None = None
    returns: dict[str, Any] | None = None


@final
class _Manifest(BaseModel):
    """The ``tasks.list`` reply: the environment's tasks and its capabilities, at their
    environment-native addresses, for introspection without opening a session."""

    tasks: list[_TaskEntry]
    capabilities: list[Capability]


async def _read_request(reader: asyncio.StreamReader) -> _Request | None:
    """The next request on ``reader``; None on EOF."""
    frame = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    if frame is None:
        return None
    try:
        return _Request.model_validate(frame)
    except ValidationError as exc:
        raise InvalidFrameError(f"frame is not a request: {grade_problems(exc)}") from exc


def _params(model: type[Result], request: _Request) -> Result:
    """``request``'s params as ``model``; invalid ones refuse the request."""
    try:
        return model.model_validate(request.params)
    except ValidationError as exc:
        raise HudProtocolError(f"{request.method}: {grade_problems(exc)}") from exc


async def _send_error(writer: asyncio.StreamWriter, msg_id: int | str | None, message: str) -> None:
    """Answer request ``msg_id`` (None when it could not be read) with an error; one whose
    message outgrows the control limit reports that instead."""
    try:
        await send_frame(
            writer, error(msg_id, -32000, message), max_bytes=CONTROL_FRAME_LIMIT_BYTES
        )
    except FrameTooLargeError as exc:
        await send_frame(writer, error(msg_id, -32000, str(exc)))


@final
class _Connection:
    """One control connection: the session its ``hello`` opened, and the task call it awaits.

    tasks.start and tasks.grade run the task's own code, which can take as long as it
    likes, so the connection awaits them beside its read loop: a hang-up still reaches the
    call, and any other request meanwhile is refused.
    """

    def __init__(self, channel: _ControlChannel, writer: asyncio.StreamWriter) -> None:
        self.channel = channel
        self.writer = writer
        self.session: Session | None = None
        self._work: asyncio.Task[None] | None = None

    async def serve(self, first: _Request, reader: asyncio.StreamReader) -> None:
        # The first frame is already read.
        next_frame: asyncio.Future[_Request | None] = asyncio.get_running_loop().create_future()
        next_frame.set_result(first)
        try:
            while True:
                waiting: set[asyncio.Future[Any]] = {next_frame}
                if self._work is not None:
                    waiting.add(self._work)
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if self._work is not None and self._work in done:
                    # A failure that escaped the handler ends the connection.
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
                elif request.method in (Method.TASKS_START, Method.TASKS_GRADE):
                    self._work = asyncio.create_task(self._respond(request))
                else:
                    await self._respond(request)
        finally:
            next_frame.cancel()
            await self._stop_work()

    async def _stop_work(self) -> None:
        """Stop awaiting the call; the call itself stays with the session."""
        if self._work is None:
            return
        stopping, self._work = self._work, None
        stopping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stopping

    async def _respond(self, request: _Request) -> None:
        """Answer one request: a notification runs without a reply."""
        try:
            result: BaseModel
            match request.method:
                case Method.HELLO:
                    if request.params:
                        raise HudProtocolError(
                            f"hello takes no params, got {sorted(request.params)}"
                        )
                    if self.session is None:
                        self.session = await self.channel.open_session()
                    result = HelloResult(session_id=self.session.session_id)
                case Method.TASKS_LIST:
                    env = self.channel.env
                    # env.start() ran before serving, so hook-published capabilities are
                    # concrete here.
                    result = _Manifest(
                        tasks=[_task_entry(task) for task in env.tasks.values()],
                        capabilities=env.capabilities,
                    )
                case Method.TASKS_START | Method.TASKS_GRADE:
                    if (session := self.session) is None:
                        raise HudProtocolError(f"{request.method}: send hello first")
                    call: Coroutine[Any, Any, Setup | Grade]
                    if request.method == Method.TASKS_START:
                        start = _params(TaskStart, request)
                        call = session.start_task(start.id, start.args)
                    else:
                        call = session.grade(_params(TaskGrade, request).answer)
                    running = asyncio.create_task(call)
                    self.channel.running[session.session_id] = running
                    # Shielded: the connection can stop waiting while the call runs on.
                    result = await asyncio.shield(running)
                case _:
                    raise HudProtocolError(f"method not found: {request.method}")
            if request.id is None:
                return
            try:
                await send_frame(
                    self.writer,
                    reply(request.id, result.model_dump(mode="json")),
                    max_bytes=CONTROL_FRAME_LIMIT_BYTES,
                )
            except FrameTooLargeError:
                if request.method == Method.TASKS_START and self.session is not None:
                    await self.session.cancel()  # its prompt never reaches the client
                raise
        except HudProtocolError as exc:
            if request.id is not None:
                await _send_error(self.writer, request.id, exc.message)
        except Exception as exc:
            LOGGER.exception("error handling %s", request.method)
            if request.id is not None:
                await _send_error(self.writer, request.id, str(exc))


def _task_entry(task: TaskTemplate[Any]) -> _TaskEntry:
    declared = {
        key: TypeAdapter(typ).json_schema()
        for key, typ in (("input", task.input_type), ("returns", task.return_type))
        if typ is not None
    }
    return _TaskEntry(
        id=task.id, description=task.description, args=_args_json_schema(task.sig), **declared
    )


def _args_json_schema(sig: inspect.Signature) -> dict[str, Any]:
    """JSON Schema for a task function's parameters, published in the ``tasks.list`` manifest.

    The platform validates stored task args against it and renders argument forms
    from it. Unannotated parameters accept anything.
    """
    fields: dict[str, Any] = {}
    allow_additional = False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            allow_additional = True
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        annotation = Any if param.annotation is inspect.Parameter.empty else param.annotation
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (annotation, default)
    schema = create_model("TaskArgs", **fields).model_json_schema()
    schema.pop("title", None)
    schema["additionalProperties"] = allow_additional
    return schema


async def _stream(
    channel: _ControlChannel,
    request: _Request,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """One capability stream: dial the resolved daemon and splice raw bytes, or, with an
    ``observation``, serve that observation of the capability on the stream.

    With a ``session_id`` the capability resolves through that session's run, so a
    capability its setup added is reachable only while the run holds it.
    """
    try:
        tunnel = _params(TunnelOpen, request)
        name = tunnel.capability
        if tunnel.session_id is None:
            capability = channel.env.capability(name)
        elif (session := channel.session(tunnel.session_id)) is None:
            raise ValueError(f"tunnel.open: unknown session {tunnel.session_id!r}")
        else:
            capability = session.capability(name)
        if tunnel.observation is not None:
            if tunnel.observation not in capability.observations:
                raise ValueError(
                    f"tunnel.open: capability {name!r} declares no observation "
                    f"{tunnel.observation!r}"
                )
            target: FileTracker | Streams = channel.env.file_tracker(name)
        else:
            parts = urlsplit(capability.url)
            if parts.hostname is None or parts.port is None:
                raise ValueError(f"capability {name!r} has no host:port to tunnel to")
            target = await asyncio.open_connection(parts.hostname, parts.port)
    except (HudProtocolError, KeyError, ValueError, OSError) as exc:
        refusal = exc.message if isinstance(exc, HudProtocolError) else str(exc)
        LOGGER.warning("refusing capability stream: %s", refusal)
        if request.id is not None:
            await _send_error(writer, request.id, refusal)
        return
    try:
        if request.id is not None:
            await send_frame(writer, reply(request.id, {}), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
        if isinstance(target, tuple):
            await splice((reader, writer), target)
        else:
            await _observe(target, reader, writer)
    finally:
        if isinstance(target, tuple):
            target[1].close()
            with contextlib.suppress(OSError):
                await target[1].wait_closed()


async def _observe(
    tracker: FileTracker, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Answer ``open``, ``poll`` and ``close`` on one observation's stream until ``close``
    or the session hangs up."""
    while (request := await _read_request(reader)) is not None:
        if request.id is None:
            await _send_error(writer, None, "observation calls take an id")
            continue
        if request.method not in get_args(ObservationCall):
            await _send_error(writer, request.id, f"observation: no call {request.method!r}")
            continue
        call = cast("ObservationCall", request.method)
        try:
            records = await asyncio.to_thread(tracker.observe, call)
        except OSError as exc:
            LOGGER.warning("observation %r failed: %s", call, exc)
            await _send_error(writer, request.id, f"observation {call!r}: {exc}")
            continue
        await send_frame(
            writer,
            reply(request.id, ObservationReply(records=records).model_dump(mode="json")),
            max_bytes=OBSERVATION_FRAME_LIMIT_BYTES,
        )
        if call == "close":
            return


@contextlib.asynccontextmanager
async def bind(
    env: Environment, host: str = "127.0.0.1", port: int = 0
) -> AsyncGenerator[asyncio.Server]:
    """Accept control connections for the started ``env`` until the block exits.

    A connection's first frame decides what it is: ``tunnel.open`` opens one raw
    capability stream; anything else begins a JSON-RPC control session. On exit the
    server closes, its connections are cut, and its open sessions close, cancelling
    their tasks.
    """
    channel = _ControlChannel(env)
    # Tracked so shutdown cancels handlers instead of abandoning them mid-splice.
    handlers: set[asyncio.Task[None]] = set()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        handlers.add(task)
        task.add_done_callback(handlers.discard)
        try:
            first = await _read_request(reader)
            if first is None:
                return
            if first.method == Method.TUNNEL_OPEN:
                await _stream(channel, first, reader, writer)
            else:
                connection = _Connection(channel, writer)
                try:
                    await connection.serve(first, reader)
                finally:
                    if connection.session is not None:
                        await channel.close_session(connection.session)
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
        await channel.close()
        await server.wait_closed()


async def serve(env: Environment, host: str = "127.0.0.1", port: int = 0) -> None:
    """Start ``env``'s daemons and serve its control channel until cancelled."""
    await env.start()
    try:
        async with bind(env, host, port) as server:
            port_line = f"{PORT_ANNOUNCEMENT}{server.sockets[0].getsockname()[1]}"
            print(port_line, flush=True)  # noqa: T201 - SubprocessRuntime reads this from stdout
            # The bound server is already accepting. Not serve_forever(): cancelling it
            # waits for open connections to close, and only leaving bind() closes them.
            await asyncio.Event().wait()
    finally:
        await env.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a HUD environment from source.")
    parser.add_argument("path", help="A .py file or a directory defining an Environment.")
    parser.add_argument("--env", default=None, help="Environment name when several are defined.")
    parser.add_argument(
        "--host", default="127.0.0.1", help="Interface to bind (0.0.0.0 inside containers)."
    )
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = ephemeral).")
    args = parser.parse_args()
    run_until_terminated(serve(load_environment(args.path, name=args.env), args.host, args.port))


if __name__ == "__main__":
    main()
