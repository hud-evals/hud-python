from __future__ import annotations

import asyncio
import json
from enum import StrEnum
from typing import TYPE_CHECKING, Any, final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hud.types.capability import Capability
from hud.types.content import PromptMessage
from hud.types.trace import Failure, Observation
from hud.utils.exceptions import HudError
from hud.utils.validation import validation_problems

if TYPE_CHECKING:
    from hud.runtimes.dial import Streams


CONTROL_FRAME_LIMIT_BYTES = 16 * 1024 * 1024
OBSERVATION_FRAME_LIMIT_BYTES = 160 * 1024 * 1024


class Method(StrEnum):
    """The control channel's methods; ``tunnel.open`` is only ever a connection's first frame."""

    HELLO = "hello"
    MANIFEST = "manifest"
    TASKS_SETUP = "tasks.setup"
    TASKS_GRADE = "tasks.grade"
    OBSERVE = "observe"
    TUNNEL_OPEN = "tunnel.open"


class HudProtocolError(HudError, RuntimeError):
    """A JSON-RPC error reply, or a reply that is not its method's result."""

    def __init__(self, message: str, *, code: int = -32000, failure: Failure | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.failure = failure

    def __str__(self) -> str:
        return f"hud rpc error {self.code}: {self.message}"


class InvalidFrameError(ValueError): ...


class FrameTooLargeError(ValueError): ...


@final
class Hello(BaseModel):
    """``hello`` params: the id its caller chose for the run this connection serves."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")


@final
class Opened(BaseModel):
    """The empty reply to ``hello`` and ``tunnel.open``."""


@final
class TaskSetup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    args: dict[str, Any] = Field(default_factory=dict)


@final
class Envelope(Capability, extra="allow"):
    """A capability as it arrived, still holding whatever fields its protocol gave it."""


@final
class SetupReply(BaseModel):
    prompt: list[PromptMessage]
    capabilities: list[Envelope]


@final
class TaskGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Any = None


@final
class TunnelOpen(BaseModel):
    """``tunnel.open`` params; ``session_id`` routes it through that session's run."""

    model_config = ConfigDict(extra="forbid")

    capability: str
    session_id: str | None = None


@final
class Observe(BaseModel):
    """``observe`` params; ``final`` once the agent's access has ended."""

    model_config = ConfigDict(extra="forbid")

    final: bool = False


@final
class ObservationReply(BaseModel):
    records: list[Observation]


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


def error(
    msg_id: int | str | None, code: int, message: str, *, failure: Failure | None = None
) -> dict[str, Any]:
    """A JSON-RPC 2.0 error response; its ``data`` is ``failure``, HUD's classification."""
    body: dict[str, Any] = {"code": code, "message": message}
    if failure is not None:
        body["data"] = failure.model_dump()
    return {"jsonrpc": "2.0", "id": msg_id, "error": body}


def _refusal(body: dict[str, Any]) -> HudProtocolError:
    message = str(body.get("message", ""))
    code = int(body.get("code", -32000))
    if (data := body.get("data")) is None:
        return HudProtocolError(message, code=code)
    try:
        failure = Failure.model_validate(data)
    except ValidationError as exc:
        return HudProtocolError(
            f"{message} (its data is not a HUD error classification: {validation_problems(exc)})",
            code=code,
        )
    return HudProtocolError(message, code=code, failure=failure)


async def call[Result: BaseModel](
    streams: Streams,
    method: Method,
    params: BaseModel,
    result: type[Result],
    *,
    msg_id: int,
    max_bytes: int,
) -> Result:
    """Send one request on ``streams`` and return its reply as ``result``."""
    name = str(method)
    reader, writer = streams
    request = {
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": name,
        "params": params.model_dump(mode="json"),
    }
    await send_frame(writer, request, max_bytes=CONTROL_FRAME_LIMIT_BYTES)
    answer = await read_frame(reader, max_bytes=max_bytes)
    if answer is None:
        raise EOFError(f"the peer closed the stream during {name!r}")
    if (refused := answer.get("error")) is not None:
        raise _refusal(refused)
    if answer.get("id") != msg_id:
        raise InvalidFrameError(f"{name!r}: the reply answers request {answer.get('id')!r}")
    try:
        return result.model_validate(answer.get("result"), by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(f"{name!r}: {validation_problems(exc)}") from exc
