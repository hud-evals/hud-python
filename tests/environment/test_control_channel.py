"""The control channel as a peer speaks it: a task's typed start and answer, how a
session's template is torn down, a request at the frame limit, sessions that drop and
resume, capability streams tunneled through its port, and malformed frames."""

from __future__ import annotations

import asyncio
import warnings
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import pytest
from pydantic import BaseModel

from hud import Environment, Grade, Task
from hud.capabilities import Capability
from hud.clients import connect
from hud.runtime import LocalRuntime
from hud.utils.exceptions import HudDeprecationWarning
from tests.environment.conftest import FRAME_LIMIT, encode, wire

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class Point(BaseModel):
    x: int
    y: int


class Payload(BaseModel):
    text: str


@pytest.mark.parametrize(
    ("args", "prompt"),
    [
        ({"mode": '"upper"', "payload": '{"text":"hello"}', "retries": "3"}, "HELLO!!!"),
        ({"mode": "lower", "payload": {"text": "HeLLo"}}, "hello"),
        ({"mode": "upper", "payload": {"text": "hi"}, "retries": None}, "HI"),
    ],
    ids=["json-strings-are-parsed-to-their-types", "native-values-validate", "none-is-kept"],
)
async def test_start_arguments_arrive_as_their_annotated_types(
    args: dict[str, Any], prompt: str
) -> None:
    env = Environment("typed")

    @env.template()
    async def shout(mode: Literal["upper", "lower"], payload: Payload, retries: int | None = None):
        text = payload.text.upper() if mode == "upper" else payload.text.lower()
        yield text + "!" * (retries or 0)
        yield 1.0

    async with LocalRuntime(env)(Task(env="typed", id="x")) as runtime, wire(runtime.url) as peer:
        started = await peer.call("tasks.start", {"id": "shout", "args": args})

    assert started["result"] == {"prompt": prompt}


TEXT = {"type": "text", "text": "hi"}
# what a template yields first, then grades with (``None`` returns), -> what the
# warnings say hud v0.7.0 does with it
TEMPLATE_FORMS: dict[str, tuple[Any, Any, list[str]]] = {
    "a-text-prompt-and-a-reward": ("hi", lambda: 1.0, []),
    "prompt-messages-and-a-grade": (
        [{"role": "user", "content": TEXT}, {"role": "assistant", "content": TEXT}],
        lambda: Grade(reward=0.5),
        [],
    ),
    "a-start-frame-dict": ({"prompt": "hi", "bindings": {}}, lambda: 1.0, ["start frame dict"]),
    "a-system-turn": ([{"role": "system", "content": TEXT}], lambda: 1.0, ["yielding the prompt"]),
    "a-chat-turn-with-string-content": (
        [{"role": "user", "content": "hi"}],
        lambda: 1.0,
        ["yielding the prompt"],
    ),
    "a-turn-of-several-blocks": (
        [{"role": "user", "content": [TEXT, TEXT]}],
        lambda: 1.0,
        ["yielding the prompt"],
    ),
    "a-grade-without-a-reward": ("hi", lambda: Grade(), ["`Grade` without a reward"]),
    "no-reward": ("hi", None, ["returning without yielding a reward"]),
}


@pytest.mark.parametrize("form", sorted(TEMPLATE_FORMS))
async def test_a_template_form_hud_v0_7_refuses_warns_and_still_runs(form: str) -> None:
    first, grade, expected = TEMPLATE_FORMS[form]
    env = Environment("forms")

    @env.template()
    async def task():
        yield first
        if grade is not None:
            yield grade()

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        async with (
            LocalRuntime(env)(Task(env="forms", id="x")) as runtime,
            wire(runtime.url) as peer,
        ):
            started = await peer.call("tasks.start", {"id": "task", "args": {}})
            graded = await peer.call("tasks.grade", {"answer": "a"})

    warned = [str(w.message) for w in record if w.category is HudDeprecationWarning]
    assert "result" in started and "result" in graded, (started, graded)
    assert len(warned) == len(expected), warned
    for message, fragment in zip(warned, expected, strict=True):
        assert fragment in message and "in hud v0.7.0" in message, message


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"payload": '{"text": "hi"}'}, ["argument 'payload' sent as a JSON string"]),
        ({"payload": {"text": "hi"}, "retries": "3"}, []),
    ],
    ids=["an-object-sent-as-a-json-string-warns", "values-and-scalar-strings-do-not"],
)
async def test_a_task_argument_hud_v0_7_refuses_warns(
    args: dict[str, Any], expected: list[str]
) -> None:
    env = Environment("typed")

    @env.template()
    async def echo(payload: Payload, retries: int = 0):
        yield payload.text * (retries or 1)
        yield 1.0

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        async with (
            LocalRuntime(env)(Task(env="typed", id="x")) as runtime,
            wire(runtime.url) as peer,
        ):
            started = await peer.call("tasks.start", {"id": "echo", "args": args})

    warned = [str(w.message) for w in record if w.category is HudDeprecationWarning]
    assert "result" in started, started
    assert len(warned) == len(expected), warned
    for message, fragment in zip(warned, expected, strict=True):
        assert fragment in message and "in hud v0.7.0" in message, message


@pytest.mark.parametrize(
    ("answer", "content"),
    [('{"x": 1, "y": 2}', {"x": 1, "y": 2}), ("about (1, 2)", "about (1, 2)")],
    ids=["an-answer-of-the-type-is-parsed", "any-other-answer-arrives-as-written"],
)
async def test_a_declared_return_type_parses_the_answer_and_keeps_it_raw(
    answer: str, content: Any
) -> None:
    env = Environment("structured")

    @env.template(returns=Point)
    async def point():
        answer = yield "Name a point."
        parsed = answer.content
        yield {
            "score": 1.0 if isinstance(parsed, Point) else 0.0,
            "parsed": parsed.model_dump() if isinstance(parsed, Point) else parsed,
            "raw": answer.raw,
        }

    async with (
        LocalRuntime(env)(Task(env="structured", id="x")) as runtime,
        wire(runtime.url) as peer,
    ):
        await peer.call("tasks.start", {"id": "point"})
        graded = (await peer.call("tasks.grade", {"answer": answer}))["result"]

    assert (graded["parsed"], graded["raw"]) == (content, answer)


@pytest.mark.parametrize(
    ("method", "params", "reply"),
    [
        ("tasks.cancel", None, {"cancelled": True}),
        ("bye", None, {"goodbye": True}),
        ("tasks.grade", {"answer": "x"}, {"score": 1.0}),
        ("tasks.start", {"id": "hold", "args": {"name": "second"}}, {"prompt": "holding second"}),
    ],
    ids=["cancel", "bye", "grade", "a-new-start"],
)
async def test_ending_a_sessions_task_closes_its_template(
    method: str, params: dict[str, Any] | None, reply: dict[str, Any]
) -> None:
    events = []
    env = Environment("held")

    @env.template()
    async def hold(name: str):
        try:
            yield f"holding {name}"
            yield 1.0
        finally:
            events.append(f"closed {name}")

    async with LocalRuntime(env)(Task(env="held", id="x")) as runtime, wire(runtime.url) as peer:
        await peer.call("tasks.start", {"id": "hold", "args": {"name": "first"}})
        answered = await peer.call(method, params)
        closed = list(events)

    assert (reply.items() <= answered["result"].items(), closed) == (True, ["closed first"])


def stalled(events: list[str]) -> Environment:
    env = Environment("stalled")

    @env.template()
    async def stall():
        try:
            yield "go"
            await asyncio.Event().wait()
            yield 1.0
        finally:
            events.append("closed")

    return env


@pytest.mark.parametrize("ending", ["cancel", "hang-up"])
async def test_a_grade_still_running_ends_with_its_session(ending: str) -> None:
    events: list[str] = []
    async with LocalRuntime(stalled(events))(Task(env="stalled", id="stall")) as runtime:
        async with wire(runtime.url) as peer:
            await peer.call("tasks.start", {"id": "stall"})
            await peer.send("tasks.grade", {"answer": "x"})
            if ending == "cancel":
                await peer.call("tasks.cancel")
            else:
                await peer.hang_up()
        closed = list(events)

    assert closed == ["closed"]


def start_of_size(size: int) -> dict[str, Any]:
    """A ``tasks.start`` frame for ``echo`` of exactly ``size`` bytes, without its newline."""
    frame: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tasks.start",
        "params": {"id": "echo", "args": {"data": ""}},
    }
    frame["params"]["args"]["data"] = "x" * (size - (len(encode(frame)) - 1))
    return frame


async def test_a_request_at_the_frame_limit_round_trips_its_payload() -> None:
    env = Environment("limits")

    @env.template()
    async def echo(data: str):
        yield data
        yield 1.0

    frame = start_of_size(FRAME_LIMIT)
    async with LocalRuntime(env)(Task(env="limits", id="x")) as runtime, wire(runtime.url) as peer:
        await peer.write(encode(frame))
        started = await peer.read()
        graded = await peer.call("tasks.grade", {"answer": "done"})

    data = frame["params"]["args"]["data"]
    assert started is not None
    assert (started["result"]["prompt"], graded["result"]["score"]) == (data, 1.0)


def tagged() -> Environment:
    env = Environment("sessions")

    @env.template()
    async def echo(tag: str):
        yield f"go {tag}"
        yield {"score": 1.0, "tag": tag}

    return env


async def test_concurrent_sessions_each_grade_their_own_task() -> None:
    async with (
        LocalRuntime(tagged())(Task(env="sessions", id="echo")) as runtime,
        wire(runtime.url) as a,
        wire(runtime.url) as b,
    ):
        await a.call("tasks.start", {"id": "echo", "args": {"tag": "a"}})
        await b.call("tasks.start", {"id": "echo", "args": {"tag": "b"}})
        graded = [
            (await peer.call("tasks.grade", {"answer": "x"}))["result"]["tag"] for peer in (a, b)
        ]

    assert graded == ["a", "b"]


async def test_a_session_dropped_before_its_prompt_is_resumed_by_its_id_and_graded() -> None:
    async with LocalRuntime(tagged())(Task(env="sessions", id="echo")) as runtime:
        async with wire(runtime.url) as a:
            session = (await a.call("hello", {}))["result"]["session_id"]
            await a.send("tasks.start", {"id": "echo", "args": {"tag": "parked"}})
            await a.hang_up()
        async with wire(runtime.url) as b:
            resumed = (await b.call("hello", {"session_id": session}))["result"]["session_id"]
            graded = await b.call("tasks.grade", {"answer": "x"})

    assert (resumed, graded["result"]["tag"]) == (session, "parked")


async def test_a_plain_grade_adopts_the_only_parked_session() -> None:
    async with LocalRuntime(tagged())(Task(env="sessions", id="echo")) as runtime:
        async with wire(runtime.url) as a:
            await a.call("tasks.start", {"id": "echo", "args": {"tag": "parked"}})
        async with wire(runtime.url) as b:
            graded = await b.call("tasks.grade", {"answer": "x"})

    assert graded["result"]["tag"] == "parked"


async def test_a_session_with_a_live_connection_cannot_be_resumed() -> None:
    async with (
        LocalRuntime(tagged())(Task(env="sessions", id="echo")) as runtime,
        wire(runtime.url) as a,
        wire(runtime.url) as b,
    ):
        session = (await a.call("hello", {}))["result"]["session_id"]
        await a.call("tasks.start", {"id": "echo", "args": {"tag": "a"}})
        refused = await b.call("hello", {"session_id": session})
        graded = await a.call("tasks.grade", {"answer": "x"})

    assert refused["error"]["code"] == -32600
    assert graded["result"]["tag"] == "a"


@pytest.fixture
async def echo_port() -> AsyncIterator[int]:
    """A daemon on the environment's network that echoes every byte back."""

    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    yield server.sockets[0].getsockname()[1]
    server.close()
    await server.wait_closed()


def echo_env(port: int) -> Environment:
    return Environment(
        "echo-env",
        capabilities=[Capability(name="echo", protocol="rfb/3.8", url=f"rfb://127.0.0.1:{port}")],
    )


async def round_trip(host: str | None, port: int | None, payload: bytes) -> bytes:
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(payload)
    await writer.drain()
    data = await reader.readexactly(len(payload))
    writer.close()
    await writer.wait_closed()
    return data


async def test_concurrent_tunnel_streams_do_not_interleave(echo_port: int) -> None:
    payloads = [f"stream-{i}".encode() * 100 for i in range(8)]

    env = echo_env(echo_port)
    async with (
        LocalRuntime(env)(Task(env=env.name, id="scenario")) as runtime,
        connect(runtime) as client,
    ):
        binding = urlsplit(client.binding("echo").url)
        echoed = await asyncio.gather(
            *(round_trip(binding.hostname, binding.port, payload) for payload in payloads)
        )

    assert echoed == payloads


@pytest.mark.parametrize("preface_size", [128, FRAME_LIMIT])
async def test_raw_bytes_sent_with_the_preface_reach_the_daemon(
    echo_port: int, preface_size: int
) -> None:
    preface: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tunnel.open",
        "params": {"capability": "echo"},
        "padding": "",
    }
    preface["padding"] = "x" * (preface_size - (len(encode(preface)) - 1))
    env = echo_env(echo_port)

    async with (
        LocalRuntime(env)(Task(env=env.name, id="tunnel")) as runtime,
        wire(runtime.url) as stream,
    ):
        await stream.write(encode(preface) + b"raw bytes")
        opened = await stream.read()
        echoed = await asyncio.wait_for(stream.reader.readexactly(9), timeout=30)

    assert opened == {"jsonrpc": "2.0", "id": 1, "result": {"capability": "echo"}}
    assert echoed == b"raw bytes"


@pytest.mark.parametrize("frame", [b"\n", b"\xff\n", b"[]\n"], ids=["json", "encoding", "shape"])
@pytest.mark.parametrize("after_hello", [False, True], ids=["first-frame", "session-frame"])
async def test_malformed_frames_close_only_their_connection_without_a_traceback(
    frame: bytes, after_hello: bool, caplog: pytest.LogCaptureFixture
) -> None:
    env = Environment("malformed")
    async with LocalRuntime(env)(Task(env="malformed", id="x")) as runtime:
        async with wire(runtime.url) as peer:
            if after_hello:
                await peer.call("hello")
            await peer.write(frame)
            assert await peer.read() is None
        async with wire(runtime.url) as healthy:
            response = await healthy.call("hello")
            assert response["result"]["env"]["name"] == "malformed"

    warnings = [
        record
        for record in caplog.records
        if record.name == "hud.environment.server" and record.levelname == "WARNING"
    ]
    assert len(warnings) == 1
    assert not any(record.exc_info for record in caplog.records)
