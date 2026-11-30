"""JSON-RPC framing and byte splicing shared by the environment's servers and clients."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    import asyncssh

    from hud.runtime.dial import Streams


CONTROL_FRAME_LIMIT_BYTES = 16 * 1024 * 1024
# An observation's ``close`` reply can carry a 50 MiB diff plus base64 artifacts and JSON
# escaping.
OBSERVATION_FRAME_LIMIT_BYTES = 160 * 1024 * 1024


class InvalidFrameError(ValueError):
    """A control-channel frame is not a JSON object."""


class HudProtocolError(RuntimeError):
    """A JSON-RPC error: the env answers a request with one, and a client raises one when
    the env's reply is an error."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"hud rpc error {code}: {message}")
        self.code = code
        self.message = message


class FrameTooLargeError(ValueError):
    """An encoded JSON-RPC frame exceeds its channel's byte limit."""


# The calls an observation's stream answers, each replying with an ``ObservationReply``.
ObservationCall: TypeAlias = Literal["open", "poll", "close"]


class ObservationRecord(BaseModel):
    """One record an observation reports; ``name`` suffixes the observation's span name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    payload: dict[str, Any]


class ObservationReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[ObservationRecord]


def encode_frame(msg: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
    """Encode and validate a newline-delimited JSON frame."""
    data = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if max_bytes is not None and len(data) > max_bytes:
        frame = f"{msg['method']!r} request" if "method" in msg else "response"
        raise FrameTooLargeError(
            f"Control-channel {frame} is {len(data)} bytes; limit is {max_bytes} bytes "
            "(excluding the newline). Reduce inline JSON; pass large task data by file ID "
            "and load it inside the environment."
        )
    return data + b"\n"


async def send_frame(
    writer: asyncio.StreamWriter,
    msg: dict[str, Any],
    *,
    max_bytes: int | None = None,
) -> None:
    """Write one newline-delimited JSON frame and flush."""
    writer.write(encode_frame(msg, max_bytes=max_bytes))
    await writer.drain()


async def read_frame(
    reader: asyncio.StreamReader, *, max_bytes: int | None = None
) -> dict[str, Any] | None:
    """Read one frame; None on EOF. Oversized frames require closing the connection."""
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
        msg = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidFrameError("frame is not valid JSON") from exc
    if not isinstance(msg, dict):
        raise InvalidFrameError("frame must be a JSON object")
    return msg


async def call(
    streams: Streams, msg_id: int, method: str, params: dict[str, Any], *, max_bytes: int
) -> dict[str, Any]:
    """Send one JSON-RPC request on ``streams`` and return its result.

    An error reply raises ``HudProtocolError``; a closed stream ``EOFError``; a reply to
    another request ``InvalidFrameError``, since the stream is then out of step.
    """
    reader, writer = streams
    await send_frame(
        writer,
        {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params},
        max_bytes=CONTROL_FRAME_LIMIT_BYTES,
    )
    answer = await read_frame(reader, max_bytes=max_bytes)
    if answer is None:
        raise EOFError(f"the peer closed the stream during {method!r}")
    if (failure := answer.get("error")) is not None:
        raise HudProtocolError(int(failure.get("code", -32000)), str(failure.get("message", "")))
    if answer.get("id") != msg_id:
        raise InvalidFrameError(f"{method!r}: the reply answers request {answer.get('id')!r}")
    result = answer.get("result")
    if not isinstance(result, dict):
        raise HudProtocolError(-32603, f"{method!r}: the result is not an object")
    return result


def reply(msg_id: int | str, result: dict[str, Any]) -> dict[str, Any]:
    """JSON-RPC 2.0 success response."""
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def error(msg_id: int | str | None, code: int, message: str) -> dict[str, Any]:
    """JSON-RPC 2.0 error response."""
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    # Resets are a normal end for tunneled streams (an SSH client hanging up, a container
    # dying). A reset carries no EOF, so close the far side or it waits forever.
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        writer.close()
        return
    if writer.can_write_eof():
        with contextlib.suppress(OSError):
            writer.write_eof()


async def splice(
    a: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    b: tuple[asyncio.StreamReader, asyncio.StreamWriter],
) -> None:
    """Pipe two byte streams into each other until both directions hit EOF.

    Closes both writers on the way out — under Python 3.12 an unclosed
    connection parks ``Server.wait_closed()`` forever.
    """

    async def _drain_close() -> None:
        for writer in (a[1], b[1]):
            writer.close()
        for writer in (a[1], b[1]):
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    try:
        await asyncio.gather(_pump(a[0], b[1]), _pump(b[0], a[1]))
    except GeneratorExit:
        # Abandoned at loop shutdown: awaiting here would raise "coroutine ignored
        # GeneratorExit", so close synchronously.
        for writer in (a[1], b[1]):
            writer.close()
        raise
    except BaseException:
        await _drain_close()
        raise
    else:
        await _drain_close()


async def forward_output(
    reader: asyncio.StreamReader | asyncssh.SSHReader[bytes],
    writer: asyncssh.SSHWriter[bytes],
) -> None:
    """Forward command output with SSH backpressure."""
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
