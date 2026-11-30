from __future__ import annotations

import asyncio
import json
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeVar, final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from pydantic_core import to_jsonable_python

from hud.types import Observation

if TYPE_CHECKING:
    from collections.abc import Sequence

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


@final
class Problem(BaseModel):
    """One value that failed validation: where it is, what is wrong, and what was given."""

    model_config = ConfigDict(frozen=True)

    loc: tuple[str | int, ...]
    msg: str
    input: JsonValue

    @classmethod
    def all_in(cls, error: ValidationError) -> tuple[Problem, ...]:
        """The problems ``error`` reports."""
        return tuple(
            cls(
                loc=item["loc"],
                msg=item["msg"],
                input=to_jsonable_python(item["input"], fallback=repr),
            )
            for item in error.errors(include_url=False)
        )

    def __str__(self) -> str:
        return f"{'.'.join(map(str, self.loc))!r}: {self.msg}, got {self.input!r}"


class HudProtocolError(RuntimeError):
    """A JSON-RPC error reply, or a reply that is not its method's result."""

    def __init__(
        self, message: str, *, code: int = -32000, problems: Sequence[Problem] = ()
    ) -> None:
        self.code = code
        self.message = message
        self.problems = tuple(problems)
        super().__init__("; ".join([f"hud rpc error {code}: {message}", *map(str, self.problems)]))


class InvalidFrameError(ValueError): ...


class FrameTooLargeError(ValueError): ...


@final
class HelloResult(BaseModel):
    session_id: str


@final
class TaskSetup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    args: dict[str, Any] = Field(default_factory=dict)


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
class TunnelOpened(BaseModel): ...


@final
class Observe(BaseModel):
    """``observe`` params; ``final`` once the agent's access has ended."""

    model_config = ConfigDict(extra="forbid")

    final: bool = False


@final
class ObservationReply(BaseModel):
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


@final
class _ErrorData(BaseModel):
    problems: tuple[Problem, ...] = ()


@final
class _ErrorReply(BaseModel):
    code: int = -32000
    message: str = ""
    data: _ErrorData | None = None


def error(
    msg_id: int | str | None, code: int, message: str, problems: Sequence[Problem] = ()
) -> dict[str, Any]:
    """A JSON-RPC 2.0 error response."""
    failure: dict[str, Any] = {"code": code, "message": message}
    if problems:
        failure["data"] = _ErrorData(problems=tuple(problems)).model_dump(mode="json")
    return {"jsonrpc": "2.0", "id": msg_id, "error": failure}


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
        try:
            refused = _ErrorReply.model_validate(failure)
        except ValidationError as exc:
            raise HudProtocolError(
                f"{name!r}: the error reply is malformed", problems=Problem.all_in(exc)
            ) from exc
        raise HudProtocolError(
            refused.message,
            code=refused.code,
            problems=refused.data.problems if refused.data is not None else (),
        )
    if answer.get("id") != msg_id:
        raise InvalidFrameError(f"{name!r}: the reply answers request {answer.get('id')!r}")
    try:
        return result.model_validate(answer.get("result"), by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(
            f"{name!r}: the reply is not its result", problems=Problem.all_in(exc)
        ) from exc
