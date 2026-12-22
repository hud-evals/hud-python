"""The control-channel server for an Environment (``python -m hud.environment.server``)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import logging
import secrets
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from pydantic import BaseModel, TypeAdapter, ValidationError

from hud.capabilities.connection import Connection
from hud.environment import load_environment
from hud.graders import EvaluationResult
from hud.graders.base import Grade, grade_problems
from hud.types import PromptMessage
from hud.utils.deprecation import warn_deprecated
from hud.utils.process import run_until_terminated

from .env import Answer, current_session_id
from .utils import (
    CONTROL_FRAME_LIMIT_BYTES,
    FrameTooLargeError,
    InvalidFrameError,
    encode_frame,
    error,
    read_frame,
    reply,
    send_frame,
    splice,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from .env import Environment, TaskTemplate
    from .workspace import Workspace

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


@dataclass
class _ServerState:
    handlers: set[asyncio.Task[None]]
    channel: _ControlChannel


_SERVER_STATES: WeakKeyDictionary[asyncio.Server, _ServerState] = WeakKeyDictionary()


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _coerce_args(task_id: str, sig: inspect.Signature, args: dict[str, Any]) -> dict[str, Any]:
    coerced: dict[str, Any] = {}
    for name, value in args.items():
        param = sig.parameters.get(name)
        annotation = param.annotation if param is not None else inspect.Parameter.empty
        if annotation in (inspect.Parameter.empty, Any):
            coerced[name] = value
            continue
        adapter = TypeAdapter(annotation)
        try:
            coerced[name] = adapter.validate_python(value)
            continue
        except ValidationError:
            pass
        if isinstance(value, str):
            try:
                coerced[name] = adapter.validate_json(value)
            except ValidationError:
                pass
            else:
                warn_deprecated(
                    f"Task {task_id!r} argument {name!r} sent as a JSON string",
                    "send the value itself there",
                    change="will be refused",
                )
                continue
        warn_deprecated(
            f"Task {task_id!r} argument {name!r} that does not match its annotation",
            "send a value of the annotated type",
            change="will be refused",
        )
        coerced[name] = value
    return coerced


def _build_answer(return_type: Any, payload: dict[str, Any]) -> Any:
    if return_type is None:
        return payload.get("answer")

    raw_text = payload.get("answer", "")
    adapter = TypeAdapter(return_type)
    try:
        content = (
            adapter.validate_json(raw_text)
            if isinstance(raw_text, str)
            else adapter.validate_python(raw_text)
        )
    except ValidationError:
        content = raw_text  # an unparseable answer still reaches the task to grade
    return Answer(
        content=content,
        raw=raw_text if isinstance(raw_text, str) else str(raw_text),
    )


def _setup_prompt(prompt: Any) -> bool:
    """Whether hud v0.7.0's ``Setup`` takes ``prompt``: a ``str`` or ``PromptMessage`` items."""
    if isinstance(prompt, str):
        return True
    if not isinstance(prompt, list):
        return False
    try:
        for item in cast("list[Any]", prompt):
            PromptMessage.model_validate(item)
    except ValidationError:
        return False
    return True


class TaskRunner:
    """Holds one task's suspended generator between ``tasks.start`` and ``tasks.grade``."""

    def __init__(
        self,
        task: TaskTemplate[Any],
        args: dict[str, Any] | None = None,
        *,
        stage_solution: bool = False,
    ) -> None:
        self.task = task
        self._args = args or {}
        self._stage_solution = stage_solution
        self._solution_dirs: list[Workspace] = []
        self._gen: AsyncGenerator[Any, Any] | None = None

        # Fail fast on bad args (TypeError before any side-effects run).
        try:
            task.sig.bind(**self._args)
        except TypeError as exc:
            raise TypeError(
                f"task {task.id!r}: bad args {sorted(self._args)}: {exc}",
            ) from exc

    async def start(self) -> dict[str, Any]:
        if self._stage_solution:
            self._solution_dirs = await self.task.env.claim_solution_dirs()
        self._gen = self.task.func(**_coerce_args(self.task.id, self.task.sig, self._args))
        prompt = await self._gen.__anext__()
        if isinstance(prompt, dict) and "prompt" in prompt:
            warn_deprecated(
                f"Task {self.task.id!r} yielding a start frame dict first",
                "yield `hud.Setup(prompt, capabilities=[...])` there; `data_files` has no "
                "replacement",
                change="will be refused",
            )
            frame = prompt
        else:
            frame = {"prompt": prompt}
        if not _setup_prompt(frame["prompt"]):
            warn_deprecated(
                f"Task {self.task.id!r} yielding the prompt {frame['prompt']!r}",
                "yield a `str`, or a list of `PromptMessage` (role `user` or `assistant`, one "
                "content block each) there",
                change="will be refused",
            )
        return cast("dict[str, Any]", _jsonable(frame))

    async def grade(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._gen is None:
            raise RuntimeError("task not started")
        try:
            evaluation = await self._gen.asend(_build_answer(self.task.return_type, payload))
        except StopAsyncIteration:
            warn_deprecated(
                f"Task {self.task.id!r} returning without yielding a reward (graded 0.0)",
                "yield the reward after the answer",
                change="will grade as an error",
            )
            evaluation = 0.0
        finally:
            await self.cancel()
        if isinstance(evaluation, (int, float)):
            evaluation = {"score": float(evaluation)}
        elif isinstance(evaluation, EvaluationResult):
            evaluation = {**evaluation.model_dump(exclude={"reward"}), "score": evaluation.reward}
        if isinstance(evaluation, dict) and not isinstance(evaluation.get("score"), (int, float)):
            raise TypeError(
                f"task {self.task.id!r} graded with a dict missing a numeric "
                f"'score' (keys: {sorted(evaluation)})"
            )
        try:
            grade = Grade.model_validate(_jsonable(evaluation), by_name=False)
        except ValidationError as exc:
            raise ValueError(f"task {self.task.id!r} graded with {grade_problems(exc)}") from exc
        return grade.model_dump(mode="json")

    async def cancel(self) -> None:
        solution_dirs, self._solution_dirs = self._solution_dirs, []
        try:
            # Before the template's teardown, which may discard the sandbox that holds it.
            for workspace in solution_dirs:
                await workspace.release_solution_dir()
        finally:
            if self._gen is not None:
                with contextlib.suppress(Exception):
                    await self._gen.aclose()
                self._gen = None
            await self.task.env.end_task()


class _NoTaskInProgress(RuntimeError):
    pass


async def _frames(
    first: dict[str, Any],
    reader: asyncio.StreamReader,
) -> AsyncIterator[dict[str, Any]]:
    """Yield ``first`` and then every subsequent frame until the peer hangs up."""
    msg: dict[str, Any] | None = first
    while msg is not None:
        yield msg
        msg = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)


class _ControlChannel:
    """One bound server's suspended tasks, one per session id.

    A dropped connection parks its session's task; a later connection grades it by
    resuming the session (``hello`` with its id) or, when it is the only parked
    session, by a plain ``tasks.grade``.
    """

    def __init__(self, env: Environment) -> None:
        self.env = env
        # A runner whose session is not in ``live`` is parked.
        self.runners: dict[str, TaskRunner] = {}
        self.live: set[str] = set()

    async def start(
        self, session_id: str, task_id: str, args: dict[str, Any], *, stage_solution: bool
    ) -> dict[str, Any]:
        await self._cancel_runner(session_id)
        runner = TaskRunner(self.env.tasks[task_id], args, stage_solution=stage_solution)
        self.runners[session_id] = runner
        try:
            return await runner.start()
        except BaseException:
            self.runners.pop(session_id, None)
            await runner.cancel()
            raise

    async def grade(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        runner = self.runners.pop(session_id, None)
        claim_sid = session_id
        if runner is None:
            # Grade under the parked session's id, so its session-keyed state is
            # released, not this connection's.
            claim_sid, runner = self._adopt_parked()
        token = current_session_id.set(claim_sid)
        try:
            return await runner.grade(payload)
        finally:
            current_session_id.reset(token)
            self.release_if_idle(claim_sid)

    def _adopt_parked(self) -> tuple[str, TaskRunner]:
        """Claim the parked session iff unambiguous — the blind-reconnect grade path."""
        parked = sorted(sid for sid in self.runners if sid not in self.live)
        if not parked:
            raise _NoTaskInProgress("no task in progress")
        if len(parked) > 1:
            raise _NoTaskInProgress(
                f"{len(parked)} parked sessions ({', '.join(parked)}); "
                "resume one by sending hello with its session_id"
            )
        sid = parked[0]
        return sid, self.runners.pop(sid)

    async def _cancel_runner(self, session_id: str) -> None:
        runner = self.runners.pop(session_id, None)
        if runner is None:
            return
        # Bind the session id so teardown hooks release that session's state.
        token = current_session_id.set(session_id)
        try:
            await runner.cancel()
        finally:
            current_session_id.reset(token)

    async def cancel(self, session_id: str) -> None:
        await self._cancel_runner(session_id)
        self.release_if_idle(session_id)

    def release_if_idle(self, session_id: str) -> None:
        """Release the session's connections unless it is live or has a parked task."""
        if session_id not in self.live and session_id not in self.runners:
            self.env.release_session(session_id)

    async def cancel_all(self) -> None:
        """Tear down every suspended/live task (server shutdown)."""
        for session_id in list(self.runners):
            await self.cancel(session_id)

    async def session(
        self,
        first: dict[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """One control session: JSON-RPC dispatch for the connection's lifetime."""
        await _Session(self, writer).run(first, reader)


class _Session:
    """One control connection: the session it speaks for, and the task call it runs.

    tasks.start and tasks.grade run the task's own code, which can take as long as it
    likes; they run beside the read loop so a cancel or a bye still reaches them. A
    hang-up lets a start finish and park for resume, and ends a grade, whose result
    nobody is left to receive.
    """

    def __init__(self, channel: _ControlChannel, writer: asyncio.StreamWriter) -> None:
        self.channel = channel
        self.env = channel.env
        self.writer = writer
        self.id = "sess-" + secrets.token_hex(4)
        channel.live.add(self.id)
        self._token = current_session_id.set(self.id)
        self._work: asyncio.Task[None] | None = None
        self._work_id: int | str | None = None
        self._work_method = ""

    async def run(self, first: dict[str, Any], reader: asyncio.StreamReader) -> None:
        frames = aiter(_frames(first, reader))
        next_frame: asyncio.Future[dict[str, Any]] = asyncio.ensure_future(anext(frames))
        try:
            while True:
                waiting: set[asyncio.Future[Any]] = {next_frame}
                if self._work is not None:
                    waiting.add(self._work)
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if self._work is not None and self._work in done:
                    # A failure that escaped the handler ends the session.
                    finished, self._work = self._work, None
                    finished.result()
                if next_frame not in done:
                    continue
                try:
                    msg = next_frame.result()
                except StopAsyncIteration:
                    if self._work is not None and self._work_method == "tasks.start":
                        starting, self._work = self._work, None
                        await starting
                    return
                next_frame = asyncio.ensure_future(anext(frames))
                if not await self._receive(msg):
                    return
        finally:
            next_frame.cancel()
            await self._stop_work()
            self.channel.live.discard(self.id)
            # A started task stays parked for resume or a blind grade; its session's
            # bindings are released only once nothing is parked or live, so callers
            # that abort must cancel first.
            self.channel.release_if_idle(self.id)
            current_session_id.reset(self._token)

    async def _receive(self, msg: dict[str, Any]) -> bool:
        """Act on one frame; False once the peer has said goodbye."""
        method = msg.get("method", "")
        msg_id = msg.get("id")
        if method in ("tasks.cancel", "bye"):
            if self._work is not None:
                await self._stop_work()
                await self._error(self._work_id, -32000, f"{method} interrupted the task")
            await self.channel.cancel(self.id)
            if method == "bye":
                await self._reply(msg_id, {"goodbye": True})
                return False
            await self._reply(msg_id, {"cancelled": True})
        elif self._work is not None:
            await self._error(msg_id, -32600, f"{method}: a task call is still running")
        elif method in ("tasks.start", "tasks.grade"):
            self._work = asyncio.create_task(self._handle(msg))
            self._work_id, self._work_method = msg_id, method
        else:
            await self._handle(msg)
        return True

    async def _stop_work(self) -> None:
        if self._work is None:
            return
        stopping, self._work = self._work, None
        stopping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stopping

    async def _reply(self, msg_id: int | str | None, result: dict[str, Any]) -> None:
        if msg_id is not None:
            await send_frame(
                self.writer, reply(msg_id, result), max_bytes=CONTROL_FRAME_LIMIT_BYTES
            )

    async def _error(self, msg_id: int | str | None, code: int, message: str) -> None:
        if msg_id is not None:
            await _send_control_error(self.writer, msg_id, code, message)

    async def _handle(self, msg: dict[str, Any]) -> None:
        method = msg.get("method", "")
        params = msg.get("params") or {}
        msg_id = msg.get("id")
        try:
            match method:
                case "hello":
                    await self._hello(msg_id, params)
                case "tasks.list":
                    await self._reply(
                        msg_id, {"tasks": [t.manifest_entry() for t in self.env.tasks.values()]}
                    )
                case "tasks.start":
                    await self._start(msg_id, params)
                case "tasks.grade":
                    try:
                        evaluation = await self.channel.grade(self.id, params)
                    except _NoTaskInProgress as exc:
                        await self._error(msg_id, -32600, str(exc))
                        return
                    await self._reply(msg_id, evaluation)
                case _:
                    await self._error(msg_id, -32601, f"method not found: {method}")
        except Exception as exc:
            LOGGER.exception("error handling %s", method)
            await self._error(msg_id, -32000, str(exc))

    async def _hello(self, msg_id: int | str | None, params: dict[str, Any]) -> None:
        requested = params.get("session_id")
        if requested is not None and requested != self.id:
            if not isinstance(requested, str):
                await self._error(msg_id, -32602, "hello: 'session_id' must be a string")
                return
            if requested in self.channel.live:
                await self._error(msg_id, -32600, f"session {requested!r} has a live connection")
                return
            if requested not in self.channel.runners:
                await self._error(msg_id, -32600, f"unknown session: {requested!r}")
                return
            # Resume: this connection becomes the parked session.
            self.channel.live.discard(self.id)
            self.id = requested
            self.channel.live.add(self.id)
            current_session_id.reset(self._token)
            self._token = current_session_id.set(self.id)
        raw_connections = params.get("connections", [])
        if not isinstance(raw_connections, list):
            await self._error(msg_id, -32602, "hello: 'connections' must be a list")
            return
        try:
            connections = [Connection.from_wire(connection) for connection in raw_connections]
        except ValueError as exc:
            await self._error(msg_id, -32602, f"hello: {exc}")
            return
        await self.env.bind_connections(connections, session=self.id)
        if requested is None:
            # Only a new session: a resume or a rebind must answer within its heartbeat.
            await self.env.open_session()
        # env.start() ran before serving, so hook-published capabilities (e.g. a
        # workspace's ssh address) are already concrete here.
        bindings = [c.to_manifest() for c in self.env.capabilities]
        await self._reply(
            msg_id,
            {
                "session_id": self.id,
                "env": {"name": self.env.name, "version": self.env.version},
                "bindings": bindings,
            },
        )

    async def _start(self, msg_id: int | str | None, params: dict[str, Any]) -> None:
        task_id = params.get("id")
        if not isinstance(task_id, str):
            await self._error(msg_id, -32602, "tasks.start: 'id' must be a string")
            return
        args = params.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            await self._error(msg_id, -32602, "tasks.start: 'args' must be an object")
            return
        stage_solution = params.get("stage_solution", False)
        if not isinstance(stage_solution, bool):
            await self._error(msg_id, -32602, "tasks.start: 'stage_solution' must be a boolean")
            return
        if task_id not in self.env.tasks:
            await self._error(msg_id, -32602, f"unknown task: {task_id!r}")
            return
        prompt = await self.channel.start(self.id, task_id, args, stage_solution=stage_solution)
        try:
            await self._reply(msg_id, prompt)
        except FrameTooLargeError:
            await self.channel.cancel(self.id)
            raise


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
    env: Environment,
    msg: dict[str, Any],
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """One capability stream: dial the resolved daemon and splice raw bytes."""
    msg_id = msg.get("id")
    try:
        name = (msg.get("params") or {}).get("capability")
        if not isinstance(name, str):
            raise ValueError("tunnel.open: 'capability' must be a string")
        cap = env.capability(name)
        parts = urlsplit(cap.url)
        if parts.hostname is None or parts.port is None:
            raise ValueError(f"capability {name!r} has no host:port to tunnel to")
        response = (
            encode_frame(reply(msg_id, {"capability": name}), max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            if msg_id is not None
            else None
        )
        backend = await asyncio.open_connection(parts.hostname, parts.port)
    except Exception as exc:
        LOGGER.warning("refusing capability stream: %s", exc)
        if msg_id is not None:
            code = -32602 if isinstance(exc, ValueError) else -32000
            await _send_control_error(writer, msg_id, code, str(exc))
        return
    try:
        if response is not None:
            writer.write(response)
            await writer.drain()
        await splice((reader, writer), backend)
    finally:
        backend[1].close()
        with contextlib.suppress(Exception):
            await backend[1].wait_closed()


async def bind(env: Environment, host: str = "127.0.0.1", port: int = 0) -> asyncio.Server:
    """Bind a control-channel server for ``env`` without serving it yet.

    A connection's first frame decides what it is: ``tunnel.open`` opens one raw
    capability stream; anything else begins a JSON-RPC control session.
    """
    channel = _ControlChannel(env)
    # Tracked so shutdown cancels handlers instead of abandoning them mid-splice.
    active: set[asyncio.Task[None]] = set()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            active.add(task)
            task.add_done_callback(active.discard)
        try:
            first = await read_frame(reader, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
            if first is None:
                return
            if first.get("method") == "tunnel.open":
                await _stream(env, first, reader, writer)
            else:
                await channel.session(first, reader, writer)
        except InvalidFrameError as exc:
            LOGGER.warning("rejecting control frame: %s", exc)
        except FrameTooLargeError as exc:
            await _send_control_error(writer, None, -32000, str(exc))
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    server = await asyncio.start_server(accept, host=host, port=port)
    _SERVER_STATES[server] = _ServerState(handlers=active, channel=channel)
    sock = server.sockets[0].getsockname()
    LOGGER.info("env %r bound on %s:%s", env.name, sock[0], sock[1])
    return server


async def unbind(server: asyncio.Server) -> None:
    """Close a server from ``bind``: cancel its handlers and task sessions, then wait."""
    server.close()
    state = _SERVER_STATES.pop(server)
    handlers = list(state.handlers)
    for task in handlers:
        task.cancel()
    await asyncio.gather(*handlers, return_exceptions=True)
    await state.channel.cancel_all()
    await server.wait_closed()


async def serve(env: Environment, host: str = "127.0.0.1", port: int = 0) -> None:
    """Start ``env``'s daemons and serve its control channel until cancelled."""
    await env.start()
    server: asyncio.Server | None = None
    try:
        server = await bind(env, host, port)
        port_line = f"{PORT_ANNOUNCEMENT}{server.sockets[0].getsockname()[1]}"
        # The runtimes that spawn this process read the port from its stdout.
        sys.stdout.write(f"{port_line}\n")
        sys.stdout.flush()
        # The bound server is already accepting. Not serve_forever(): cancelling it
        # waits for open connections to close, and only unbind() closes them.
        await asyncio.Event().wait()
    finally:
        if server is not None:
            await unbind(server)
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
