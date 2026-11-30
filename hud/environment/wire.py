"""The control channel's wire: newline-delimited JSON-RPC 2.0 frames, the methods a session
and a capability stream answer, and the params each method takes.

``read_frame``, ``send_frame``, ``reply`` and ``error`` are the framing alone, which processes
an environment drives use for their own JSON-RPC links; ``call`` sends one typed request on
them.
"""

from __future__ import annotations

import asyncio
import json
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hud.graders.base import grade_problems

if TYPE_CHECKING:
    from hud.runtime.dial import Streams


CONTROL_FRAME_LIMIT_BYTES = 16 * 1024 * 1024
# An observation's ``close`` reply can carry a 50 MiB diff plus base64 artifacts and JSON
# escaping.
OBSERVATION_FRAME_LIMIT_BYTES = 160 * 1024 * 1024


class Method(StrEnum):
    """The control session's methods, and ``tunnel.open``, which opens a capability stream
    instead when it is a connection's first frame."""

    HELLO = "hello"
    TASKS_LIST = "tasks.list"
    TASKS_START = "tasks.start"
    TASKS_GRADE = "tasks.grade"
    TUNNEL_OPEN = "tunnel.open"


# The calls an observation's stream answers, each replying with an ``ObservationReply``.
ObservationCall: TypeAlias = Literal["open", "poll", "close"]


class HudProtocolError(RuntimeError):
    """A JSON-RPC error: the env answers a request it refuses or fails with one, and a client
    raises one when the env's reply is an error or not the method's result."""

    def __init__(self, message: str, *, code: int = -32000) -> None:
        super().__init__(f"hud rpc error {code}: {message}")
        self.code = code
        self.message = message


class InvalidFrameError(ValueError):
    """A frame is not a JSON-RPC request or reply."""


class FrameTooLargeError(ValueError):
    """An encoded JSON-RPC frame exceeds its channel's byte limit."""


@final
class HelloResult(BaseModel):
    """``hello``'s result: the id of the session the connection opened."""

    session_id: str


@final
class TaskStart(BaseModel):
    """``tasks.start`` params; the result is the run's ``Setup``, with every capability the
    run holds: the environment's, and any its setup replaced or added."""

    model_config = ConfigDict(extra="forbid")

    id: str
    args: dict[str, Any] = Field(default_factory=dict)


@final
class TaskGrade(BaseModel):
    """``tasks.grade`` params: the agent's answer; the result is its ``Grade``."""

    model_config = ConfigDict(extra="forbid")

    answer: Any = None


@final
class TunnelOpen(BaseModel):
    """``tunnel.open`` params: the capability to reach, or the ``observation`` of it to read
    instead. ``session_id`` routes it through that session's run, where a capability the
    run's setup added lives; it is a route, not a credential, since whoever reaches the
    control port is trusted and its transport authenticates them."""

    model_config = ConfigDict(extra="forbid")

    capability: str
    session_id: str | None = None
    observation: str | None = None


@final
class TunnelOpened(BaseModel):
    """``tunnel.open``'s result: the stream is open; it carries nothing else."""


@final
class ObservationRecord(BaseModel):
    """One record an observation reports; ``name`` suffixes the observation's span name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    payload: dict[str, Any]


@final
class ObservationReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[ObservationRecord]


Result = TypeVar("Result", bound=BaseModel)


def _encode(frame: dict[str, Any], *, max_bytes: int | None) -> bytes:
    data = json.dumps(frame, separators=(",", ":")).encode("utf-8")
    if max_bytes is not None and len(data) > max_bytes:
        described = f"{frame['method']!r} request" if "method" in frame else "response"
        raise FrameTooLargeError(
            f"Control-channel {described} is {len(data)} bytes; limit is {max_bytes} bytes "
            "(excluding the newline). Reduce inline JSON; pass large task data by file ID "
            "and load it inside the environment."
        )
    return data + b"\n"


async def send_frame(
    writer: asyncio.StreamWriter, msg: dict[str, Any], *, max_bytes: int | None = None
) -> None:
    """Write one newline-delimited JSON frame and flush; one over ``max_bytes`` raises
    ``FrameTooLargeError`` before anything is written."""
    writer.write(_encode(msg, max_bytes=max_bytes))
    await writer.drain()


async def read_frame(
    reader: asyncio.StreamReader, *, max_bytes: int | None = None
) -> dict[str, Any] | None:
    """Read one frame's JSON object; None on EOF. An oversized frame requires closing the
    connection."""
    if max_bytes is None:
        line = await reader.readline()
    else:
        line = bytearray()
        while True:
            try:
                chunk = await reader.readuntil(b"\n")
            except asyncio.LimitOverrunError as exc:
                if len(line) + exc.consumed > max_bytes:
                    raise FrameTooLargeError(
                        f"Control-channel frame exceeds the limit of {max_bytes} bytes "
                        f"(received at least {len(line) + exc.consumed} bytes)."
                    ) from exc
                line.extend(await reader.readexactly(exc.consumed))
                continue
            except asyncio.IncompleteReadError as exc:
                chunk = exc.partial
            line.extend(chunk)
            size = len(line) - int(line.endswith(b"\n"))
            if size > max_bytes:
                raise FrameTooLargeError(
                    f"Control-channel frame is {size} bytes; limit is {max_bytes} bytes."
                )
            break
    if not line:
        return None
    try:
        frame = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidFrameError("frame is not valid JSON") from exc
    if not isinstance(frame, dict):
        raise InvalidFrameError("frame must be a JSON object")
    return frame


def reply(msg_id: int | str, result: dict[str, Any]) -> dict[str, Any]:
    """A JSON-RPC 2.0 success response."""
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def error(msg_id: int | str | None, code: int, message: str) -> dict[str, Any]:
    """A JSON-RPC 2.0 error response."""
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


async def call(
    streams: Streams,
    method: Method | ObservationCall,
    params: BaseModel | None,
    result: type[Result],
    *,
    msg_id: int,
    max_bytes: int,
) -> Result:
    """Send one request on ``streams`` and return its reply as ``result``.

    An error reply raises ``HudProtocolError``, as does a result of another shape; a closed
    stream ``EOFError``; a reply to another request ``InvalidFrameError``, since the stream
    is then out of step.
    """
    name = str(method)
    reader, writer = streams
    request = {
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": name,
        "params": params.model_dump(mode="json") if params is not None else {},
    }
    await send_frame(writer, request, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    answer = await read_frame(reader, max_bytes=max_bytes)
    if answer is None:
        raise EOFError(f"the peer closed the stream during {name!r}")
    if (failure := answer.get("error")) is not None:
        raise HudProtocolError(
            str(failure.get("message", "")), code=int(failure.get("code", -32000))
        )
    if answer.get("id") != msg_id:
        raise InvalidFrameError(f"{name!r}: the reply answers request {answer.get('id')!r}")
    try:
        return result.model_validate(answer.get("result"), by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(f"{name!r}: {grade_problems(exc)}") from exc
