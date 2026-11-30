"""The control channel's wire: JSON-RPC 2.0 frames, one per line, and each method's params.

``read_frame``, ``send_frame``, ``reply`` and ``error`` are the framing alone, for any JSON-RPC
link over a stream.
"""

from __future__ import annotations

import asyncio
import json
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeVar, final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hud.graders.base import grade_problems
from hud.types import Observation

if TYPE_CHECKING:
    from hud.runtime.dial import Streams


CONTROL_FRAME_LIMIT_BYTES = 16 * 1024 * 1024
# A final ``observe`` reply can carry a 50 MiB diff plus base64 artifacts and JSON escaping.
OBSERVATION_FRAME_LIMIT_BYTES = 160 * 1024 * 1024


class Method(StrEnum):
    """The control channel's methods; ``tunnel.open`` is only ever a connection's first frame."""

    HELLO = "hello"
    MANIFEST = "manifest"
    TASKS_SETUP = "tasks.setup"
    TASKS_GRADE = "tasks.grade"
    OBSERVE = "observe"
    TUNNEL_OPEN = "tunnel.open"


class HudProtocolError(RuntimeError):
    """A JSON-RPC error reply, or a reply that is not its method's result."""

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
class TaskSetup(BaseModel):
    """``tasks.setup`` params; the result is the run's ``Setup``."""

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
    """``tunnel.open`` params; ``session_id`` routes it through that session's run."""

    model_config = ConfigDict(extra="forbid")

    capability: str
    session_id: str | None = None


@final
class TunnelOpened(BaseModel):
    """``tunnel.open``'s result: the stream is open; it carries nothing else."""


@final
class Observe(BaseModel):
    """``observe`` params; ``final`` once the agent's access has ended."""

    model_config = ConfigDict(extra="forbid")

    final: bool = False


@final
class ObservationReply(BaseModel):
    """``observe``'s result: each observation's records since the last call, as spans."""

    records: list[Observation]


Result = TypeVar("Result", bound=BaseModel)


async def send_frame(
    writer: asyncio.StreamWriter, msg: dict[str, Any], *, max_bytes: int | None = None
) -> None:
    """Write one JSON frame and flush; past ``max_bytes``, raise ``FrameTooLargeError``."""
    data = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if max_bytes is not None and len(data) > max_bytes:
        described = f"{msg['method']!r} request" if "method" in msg else "response"
        raise FrameTooLargeError(
            f"Control-channel {described} is {len(data)} bytes; limit is {max_bytes} bytes "
            "(excluding the newline). Reduce inline JSON; pass large task data by file ID "
            "and load it inside the environment."
        )
    writer.write(data + b"\n")
    await writer.drain()


async def read_frame(
    reader: asyncio.StreamReader, *, max_bytes: int | None = None
) -> dict[str, Any] | None:
    """Read one JSON frame; ``None`` on EOF. Close the connection after ``FrameTooLargeError``."""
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
    method: Method,
    params: BaseModel | None,
    result: type[Result],
    *,
    msg_id: int,
    max_bytes: int,
) -> Result:
    """Send one request on ``streams`` and return its reply as ``result``.

    Raises ``HudProtocolError`` for an error or misshapen reply, ``EOFError`` when the stream
    closes, and ``InvalidFrameError`` for a reply to another request.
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
