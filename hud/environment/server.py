"""The control-channel server for an Environment (``python -m hud.environment.server``)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pydantic import BaseModel, TypeAdapter, create_model

from hud.environment import load_environment
from hud.utils.process import run_until_terminated

from .session import Session
from .utils import (
    CONTROL_FRAME_LIMIT_BYTES,
    OBSERVATION_FRAME_LIMIT_BYTES,
    FrameTooLargeError,
    HudProtocolError,
    InvalidFrameError,
    ObservationReply,
    encode_frame,
    error,
    read_frame,
    reply,
    send_frame,
    splice,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.runtime.dial import Streams

    from .env import Environment, TaskTemplate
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


class _ControlChannel:
    """The open sessions of one bound server, by id.

    A connection's first ``hello`` opens a session, which lives as long as that
    connection: when it ends, even mid-call, or says ``bye``, the session closes,
    cancelling its task and releasing its bindings.
    """

    def __init__(self, env: Environment) -> None:
        self.env = env
        self._open: dict[str, Session] = {}
        # The task start or grade each session is running.
        self.running: dict[str, asyncio.Task[dict[str, Any]]] = {}

    async def handle(
        self,
        first: dict[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Serve one control connection's requests until it hangs up."""
        connection = _Connection(self, writer)
        try:
            await connection.serve(first, reader)
        finally:
            if connection.session is not None:
                await self.close_session(connection.session)

    async def open_session(self) -> Session:
        session = await Session.open(self.env)
        self._open[session.session_id] = session
        return session

    def session(self, session_id: str) -> Session | None:
        """The open session ``session_id``, if any."""
        return self._open.get(session_id)

    async def close_session(self, session: Session) -> None:
        del self._open[session.session_id]
        await self.stop_call(session)
        await session.close()

    async def stop_call(self, session: Session) -> None:
        """Cancel the task start or grade ``session`` is running, if any."""
        if (call := self.running.pop(session.session_id, None)) is not None:
            call.cancel()
            await asyncio.wait((call,))

    async def close(self) -> None:
        """Close every open session (server shutdown)."""
        for session in list(self._open.values()):
            await self.close_session(session)


class _Connection:
    """One control connection: the session it speaks for, and the task call it awaits.

    tasks.start and tasks.grade run the task's own code, which can take as long as it
    likes, so the connection awaits them beside its read loop: a cancel or a bye still
    reaches the call, and any other request meanwhile is refused.
    """

    def __init__(self, channel: _ControlChannel, writer: asyncio.StreamWriter) -> None:
        self.channel = channel
        self.writer = writer
        self.session: Session | None = None
        self._work: asyncio.Task[bool] | None = None
        self._work_id: int | str | None = None
        self._call: asyncio.Task[dict[str, Any]] | None = None

    async def serve(self, first: dict[str, Any], reader: asyncio.StreamReader) -> None:
        # The first frame is already read.
        next_frame: asyncio.Future[dict[str, Any] | None] = (
            asyncio.get_running_loop().create_future()
        )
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
                msg = next_frame.result()
                if msg is None:
                    return
                next_frame = asyncio.ensure_future(
                    read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
                )
                if not await self._receive(msg):
                    return
        finally:
            next_frame.cancel()
            await self._stop_work()

    async def _receive(self, msg: dict[str, Any]) -> bool:
        """Act on one frame; False once the peer has said goodbye."""
        method = msg.get("method", "")
        msg_id = msg.get("id")
        if method in ("tasks.cancel", "bye"):
            if self._work is not None:
                await self._stop_work()
                if self._work_id is not None:
                    await _send_control_error(
                        self.writer, self._work_id, -32000, f"{method} interrupted the task"
                    )
        elif self._work is not None:
            if msg_id is not None:
                await _send_control_error(
                    self.writer, msg_id, -32600, f"{method}: a task call is still running"
                )
            return True
        elif method in ("tasks.start", "tasks.grade"):
            self._work = asyncio.create_task(self._respond(msg))
            self._work_id = msg_id
            return True
        return await self._respond(msg)

    async def _stop_work(self) -> None:
        """Stop awaiting the call; the call itself stays with the session."""
        if self._work is None:
            return
        stopping, self._work = self._work, None
        stopping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stopping

    async def _respond(self, msg: dict[str, Any]) -> bool:
        """Answer one request; False once it closed the session with ``bye``."""
        env = self.channel.env
        method = msg.get("method", "")
        params = msg.get("params") or {}
        msg_id = msg.get("id")
        try:
            if method == "hello":
                requested = params.get("session_id")
                if self.session is None and requested is not None:
                    raise HudProtocolError(
                        -32600,
                        f"hello: cannot attach to session {requested!r}; a session lives only "
                        "as long as the connection that opened it",
                    )
                if self.session is None:
                    self.session = await self.channel.open_session()
                elif requested not in (None, self.session.session_id):
                    raise HudProtocolError(-32600, "this connection already has a session")
                # env.start() ran before serving, so hook-published capabilities
                # are concrete here.
                result: dict[str, Any] = {
                    "session_id": self.session.session_id,
                    "bindings": [c.to_manifest() for c in env.capabilities],
                }
            elif method == "tasks.list":
                result = {
                    "tasks": [
                        _task_entry(t).model_dump(mode="json", exclude_unset=True)
                        for t in env.tasks.values()
                    ]
                }
            elif method not in ("tasks.start", "tasks.grade", "tasks.cancel", "bye"):
                raise HudProtocolError(-32601, f"method not found: {method}")
            elif (session := self.session) is None:
                raise HudProtocolError(-32600, f"{method}: send hello first")
            elif method in ("tasks.start", "tasks.grade"):
                if method == "tasks.start":
                    task_id, args = params.get("id"), params.get("args") or {}
                    if not isinstance(task_id, str):
                        raise HudProtocolError(-32602, "tasks.start: 'id' must be a string")
                    if not isinstance(args, dict):
                        raise HudProtocolError(-32602, "tasks.start: 'args' must be an object")
                    self._call = asyncio.create_task(_start(session, task_id, args))
                else:
                    self._call = asyncio.create_task(session.grade(params))
                self.channel.running[session.session_id] = self._call
                # Shielded: the connection can stop waiting while the call runs on.
                result = await asyncio.shield(self._call)
            elif method == "tasks.cancel":
                await self.channel.stop_call(session)
                await session.cancel()
                result = {"cancelled": True}
            else:
                await self.channel.close_session(session)
                self.session = None
                result = {"goodbye": True}
            if msg_id is not None:
                try:
                    await send_frame(
                        self.writer, reply(msg_id, result), max_bytes=CONTROL_FRAME_LIMIT_BYTES
                    )
                except FrameTooLargeError:
                    if method == "tasks.start" and self.session is not None:
                        await self.session.cancel()  # its prompt never reaches the client
                    raise
        except HudProtocolError as exc:
            if msg_id is not None:
                await _send_control_error(self.writer, msg_id, exc.code, exc.message)
        except Exception as exc:
            LOGGER.exception("error handling %s", method)
            if msg_id is not None:
                await _send_control_error(self.writer, msg_id, -32000, str(exc))
        return method != "bye" or self.session is not None


class _TaskEntry(BaseModel):
    """One task in the ``tasks.list`` reply: ``args`` is the JSON Schema the platform
    validates a stored task's arguments against; ``input`` and ``returns`` appear only when
    the task declares the agent's types."""

    id: str
    description: str | None
    args: dict[str, Any]
    input: dict[str, Any] | None = None
    returns: dict[str, Any] | None = None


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


async def _start(session: Session, task_id: str, args: dict[str, Any]) -> dict[str, Any]:
    """The ``tasks.start`` reply: the run's ``Setup``."""
    setup = await session.start_task(task_id, args)
    return setup.model_dump(mode="json")


async def _send_control_error(
    writer: asyncio.StreamWriter, msg_id: int | str | None, code: int, message: str
) -> None:
    try:
        frame = encode_frame(error(msg_id, code, message), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    except FrameTooLargeError as exc:
        try:
            frame = encode_frame(
                error(msg_id, -32000, str(exc)), max_bytes=CONTROL_FRAME_LIMIT_BYTES
            )
        except FrameTooLargeError:
            frame = encode_frame(error(None, -32000, str(exc)), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    writer.write(frame)
    await writer.drain()


async def _stream(
    channel: _ControlChannel,
    msg: dict[str, Any],
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """One capability stream: dial the resolved daemon and splice raw bytes, or, with an
    ``observation``, serve that observation of the capability on the stream.

    With a ``session_id`` the capability resolves through that session's run, so a
    capability its setup added is reachable only while the run holds it.
    """
    msg_id = msg.get("id")
    try:
        params = msg.get("params") or {}
        name, session_id = params.get("capability"), params.get("session_id")
        observation = params.get("observation")
        if not isinstance(name, str):
            raise ValueError("tunnel.open: 'capability' must be a string")
        if session_id is None:
            cap = channel.env.capability(name)
        elif (session := channel.session(session_id)) is None:
            raise ValueError(f"tunnel.open: unknown session {session_id!r}")
        else:
            cap = session.capability(name)
        response = (
            encode_frame(reply(msg_id, {"capability": name}), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            if msg_id is not None
            else None
        )
        if observation is not None:
            if observation not in cap.observations:
                raise ValueError(
                    f"tunnel.open: capability {name!r} declares no observation {observation!r}"
                )
            target: FileTracker | Streams = channel.env.file_tracker(name)
        else:
            parts = urlsplit(cap.url)
            if parts.hostname is None or parts.port is None:
                raise ValueError(f"capability {name!r} has no host:port to tunnel to")
            target = await asyncio.open_connection(parts.hostname, parts.port)
    except (KeyError, ValueError, OSError) as exc:
        LOGGER.warning("refusing capability stream: %s", exc)
        if msg_id is not None:
            code = -32602 if isinstance(exc, ValueError) else -32000
            await _send_control_error(writer, msg_id, code, str(exc))
        return
    try:
        if response is not None:
            writer.write(response)
            await writer.drain()
        if isinstance(target, tuple):
            await splice((reader, writer), target)
        else:
            await _observe(target, reader, writer)
    finally:
        if isinstance(target, tuple):
            target[1].close()
            with contextlib.suppress(Exception):
                await target[1].wait_closed()


async def _observe(
    tracker: FileTracker, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Answer ``open``, ``poll`` and ``close`` on one observation's stream until ``close``
    or the session hangs up."""
    while (msg := await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)) is not None:
        msg_id, call = msg.get("id"), msg.get("method")
        if msg_id is None:
            await send_frame(writer, error(None, -32600, "observation calls take an id"))
            continue
        if call not in ("open", "poll", "close"):
            await send_frame(writer, error(msg_id, -32601, f"observation: no call {call!r}"))
            continue
        try:
            records = await asyncio.to_thread(tracker.observe, call)
        except OSError as exc:
            LOGGER.warning("observation %r failed: %s", call, exc)
            await send_frame(writer, error(msg_id, -32000, f"observation {call!r}: {exc}"))
            continue
        result = ObservationReply(records=records).model_dump(mode="json")
        await send_frame(writer, reply(msg_id, result), max_bytes=OBSERVATION_FRAME_LIMIT_BYTES)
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
            first = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            if first is None:
                return
            if first.get("method") == "tunnel.open":
                await _stream(channel, first, reader, writer)
            else:
                await channel.handle(first, reader, writer)
        except InvalidFrameError as exc:
            LOGGER.warning("rejecting control frame: %s", exc)
        except FrameTooLargeError as exc:
            await _send_control_error(writer, None, -32000, str(exc))
        finally:
            with contextlib.suppress(Exception):
                writer.close()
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
        await asyncio.gather(*handlers, return_exceptions=True)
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
