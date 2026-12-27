from __future__ import annotations

import asyncio
import socket
import struct
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field

from hud import Environment, HudTask, Setup, Trace
from hud.capabilities import MCP
from hud.environment import HudProtocolError
from hud.environment.client import connect
from hud.runtimes import LocalRuntime
from hud.types import Capability
from tests.environment.conftest import CONTROL_FRAME_LIMIT_BYTES, encode, session, wire
from tests.serving import serving

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator


class Point(BaseModel):
    x: int
    y: int


class Payload(BaseModel):
    text: str


def typed() -> Environment:
    env = Environment("typed")

    @env.template()
    async def shout(mode: Literal["upper", "lower"], payload: Payload, retries: int | None = None):
        text = payload.text.upper() if mode == "upper" else payload.text.lower()
        yield text + "!" * (retries or 0)
        yield 1.0

    return env


@pytest.mark.parametrize(
    ("args", "prompt"),
    [
        ({"mode": "lower", "payload": {"text": "HeLLo"}, "retries": "3"}, "hello!!!"),
        ({"mode": "upper", "payload": {"text": "hi"}, "retries": None}, "HI"),
    ],
    ids=["native-values-validate", "none-is-kept"],
)
async def test_setup_arguments_arrive_as_their_annotated_types(
    args: dict[str, Any], prompt: str
) -> None:
    async with serving(typed()) as runtime, session(runtime.url) as peer:
        started = await peer.call("tasks.setup", {"id": "shout", "args": args})

    assert started["result"] == {
        "prompt": [{"role": "user", "content": {"type": "text", "text": prompt}}],
        "capabilities": [],
    }


async def test_an_argument_sent_as_a_json_string_is_refused_naming_it() -> None:
    args = {"mode": "upper", "payload": '{"text": "hello"}'}

    async with serving(typed()) as runtime, session(runtime.url) as peer:
        refused = await peer.call("tasks.setup", {"id": "shout", "args": args})

    assert "argument 'payload'" in refused["error"]["message"], refused


async def test_a_template_return_annotation_may_name_a_type_checking_only_import() -> None:
    env = Environment("annotated")

    @env.template()
    async def count() -> AsyncGenerator[str | float, Any]:
        yield "Count to one."
        yield 1.0

    async with serving(env) as runtime, session(runtime.url) as peer:
        started = await peer.call("tasks.setup", {"id": "count"})

    assert started["result"]["prompt"] == [
        {"role": "user", "content": {"type": "text", "text": "Count to one."}}
    ]


@pytest.mark.parametrize("placement", ["in-process", "served"])
async def test_a_session_refuses_the_same_way_in_process_and_served(placement: str) -> None:
    env = Environment("refuses")

    @env.template()
    async def broken():
        raise ValueError("no fixture data")
        yield

    host = (
        LocalRuntime(env)(HudTask(env="refuses", id="broken"))
        if placement == "in-process"
        else serving(env)
    )
    refusals = []
    async with host as runtime, connect(runtime, "run") as environment:
        for task_id in ("missing", "broken"):
            with pytest.raises(HudProtocolError) as refused:
                async with HudTask(env="refuses", id=task_id).setup(environment):
                    pass
            refusals.append((refused.value.code, refused.value.message))

    assert refusals == [
        (-32000, "unknown task: 'missing'"),
        (-32000, "no fixture data"),
    ]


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
        serving(env) as runtime,
        session(runtime.url) as peer,
    ):
        await peer.call("tasks.setup", {"id": "point"})
        graded = (await peer.call("tasks.grade", {"answer": answer}))["result"]

    assert (graded["parsed"], graded["raw"]) == (content, answer)


@pytest.mark.parametrize(
    ("method", "params", "reply"),
    [
        ("tasks.grade", {"answer": "x"}, {"score": 1.0}),
        (
            "tasks.setup",
            {"id": "hold", "args": {"name": "second"}},
            Setup("holding second").model_dump(mode="json"),
        ),
    ],
    ids=["grade", "a-new-start"],
)
async def test_ending_a_sessions_task_closes_its_template(
    method: str, params: dict[str, Any], reply: dict[str, Any]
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

    async with serving(env) as runtime, session(runtime.url) as peer:
        await peer.call("tasks.setup", {"id": "hold", "args": {"name": "first"}})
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


async def test_a_grade_still_running_ends_with_its_session() -> None:
    events: list[str] = []
    async with serving(stalled(events)) as runtime:
        async with session(runtime.url) as peer:
            await peer.call("tasks.setup", {"id": "stall"})
            await peer.send("tasks.grade", {"answer": "x"})
            await peer.hang_up()
        closed = list(events)

    assert closed == ["closed"]


async def test_a_template_whose_cleanup_fails_still_returns_its_grade() -> None:
    env = Environment("messy")

    @env.template()
    async def messy():
        try:
            yield "go"
            yield 1.0
        finally:
            raise RuntimeError("cleanup failed")

    async with serving(env) as runtime, session(runtime.url) as peer:
        await peer.call("tasks.setup", {"id": "messy"})
        graded = await peer.call("tasks.grade", {"answer": "x"})

    assert graded["result"]["score"] == 1.0


def start_of_size(size: int) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tasks.setup",
        "params": {"id": "echo", "args": {"data": ""}},
    }
    frame["params"]["args"]["data"] = "x" * (size - (len(encode(frame)) - 1))
    return frame


async def test_a_request_at_the_frame_limit_reaches_its_task() -> None:
    env = Environment("limits")

    @env.template()
    async def echo(data: str):
        yield f"{len(data)} {data[-8:]}"
        yield 1.0

    frame = start_of_size(CONTROL_FRAME_LIMIT_BYTES)
    async with serving(env) as runtime, session(runtime.url) as peer:
        await peer.write(encode(frame))
        started = await peer.read()
        graded = await peer.call("tasks.grade", {"answer": "done"})

    data = frame["params"]["args"]["data"]
    assert started is not None
    (prompt,) = started["result"]["prompt"]
    assert (prompt["content"]["text"], graded["result"]["score"]) == (
        f"{len(data)} {data[-8:]}",
        1.0,
    )


async def test_a_setup_whose_prompt_is_past_the_frame_limit_closes_its_template() -> None:
    events: list[str] = []
    env = Environment("oversized")

    @env.template()
    async def flood():
        try:
            yield "x" * CONTROL_FRAME_LIMIT_BYTES
            yield 1.0
        finally:
            events.append("closed")

    async with serving(env) as runtime, session(runtime.url) as peer:
        refused = await peer.call("tasks.setup", {"id": "flood"})
        closed = list(events)

    assert ("error" in refused, closed) == (True, ["closed"])


def tagged() -> Environment:
    env = Environment("sessions")

    @env.template()
    async def echo(tag: str):
        yield f"go {tag}"
        yield {"score": 1.0, "tag": tag}

    return env


async def test_grading_other_args_than_the_held_run_grades_a_run_of_those_args() -> None:
    async with serving(tagged()) as runtime, connect(runtime, "run") as client:
        async with HudTask(env="sessions", id="echo", args={"tag": "a"}).setup(client):
            pass
        (grade,) = await HudTask(env="sessions", id="echo", args={"tag": "b"}).grade(
            client, [Trace(content="x")]
        )

    assert grade.model_extra == {"tag": "b"}


async def test_grading_the_held_run_after_a_failed_setup_sets_it_up_again() -> None:
    async with serving(tagged()) as runtime, connect(runtime, "run") as client:
        async with HudTask(env="sessions", id="echo", args={"tag": "a"}).setup(client):
            pass
        with pytest.raises(HudProtocolError, match="bad args"):
            async with HudTask(env="sessions", id="echo", args={"label": "a"}).setup(client):
                pass
        (grade,) = await HudTask(env="sessions", id="echo", args={"tag": "a"}).grade(
            client, [Trace(content="x")]
        )

    assert grade.model_extra == {"tag": "a"}


async def test_concurrent_sessions_each_grade_their_own_task() -> None:
    async with (
        serving(tagged()) as runtime,
        session(runtime.url) as a,
        session(runtime.url) as b,
    ):
        await a.call("tasks.setup", {"id": "echo", "args": {"tag": "a"}})
        await b.call("tasks.setup", {"id": "echo", "args": {"tag": "b"}})
        graded = [
            (await peer.call("tasks.grade", {"answer": "x"}))["result"]["tag"] for peer in (a, b)
        ]

    assert graded == ["a", "b"]


async def test_a_retried_hello_opens_its_run_while_the_dropped_connection_lingers() -> None:
    async with (
        serving(tagged()) as runtime,
        wire(runtime.url) as dropped,
        wire(runtime.url) as retried,
    ):
        await dropped.call("hello", {"run_id": "run"})
        await retried.call("hello", {"run_id": "run"})
        await retried.call("tasks.setup", {"id": "echo", "args": {"tag": "a"}})
        await dropped.hang_up()
        graded = await retried.call("tasks.grade", {"answer": "x"})

    assert graded["result"]["tag"] == "a"


async def test_a_connection_cannot_set_up_a_run_another_connection_holds() -> None:
    async with (
        serving(tagged()) as runtime,
        wire(runtime.url) as a,
        wire(runtime.url) as b,
    ):
        await a.call("hello", {"run_id": "run"})
        await a.call("tasks.setup", {"id": "echo", "args": {"tag": "a"}})
        await b.call("hello", {"run_id": "run"})
        refused = await b.call("tasks.setup", {"id": "echo", "args": {"tag": "b"}})
        graded = await a.call("tasks.grade", {"answer": "x"})

    assert "run 'run' is set up on another connection" in refused["error"]["message"]
    assert graded["result"]["tag"] == "a"


@pytest.fixture
async def echo_port() -> AsyncIterator[int]:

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
    env = Environment(
        "echo-env",
        capabilities=[Capability(name="echo", protocol="echo", url=f"tcp://127.0.0.1:{port}")],
    )

    @env.template()
    async def echo():
        yield "echo"
        yield 1.0

    return env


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
        serving(env) as runtime,
        connect(runtime, "run") as client,
        HudTask(env=env.name, id="echo").setup(client) as setup,
    ):
        binding = next(cap for cap in setup.capabilities if cap.name == "echo")
        echoed = await asyncio.gather(
            *(round_trip(*binding.address, payload) for payload in payloads)
        )

    assert echoed == payloads


@pytest.mark.parametrize("preface_size", [128, CONTROL_FRAME_LIMIT_BYTES])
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
        serving(env) as runtime,
        wire(runtime.url) as stream,
    ):
        await stream.write(encode(preface) + b"raw bytes")
        opened = await stream.read()
        echoed = await asyncio.wait_for(stream.reader.readexactly(9), timeout=30)

    assert opened == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert echoed == b"raw bytes"


async def test_a_capability_added_while_serving_can_be_reached(echo_port: int) -> None:
    env = Environment("late")

    async with serving(env) as runtime, wire(runtime.url) as stream:
        env.add_capability(
            Capability(name="echo", protocol="echo", url=f"tcp://127.0.0.1:{echo_port}")
        )
        opened = await stream.call("tunnel.open", {"capability": "echo"})

    assert opened["result"] == {}


async def test_a_tunneled_stream_its_client_resets_ends_at_the_daemon() -> None:
    ended = asyncio.Event()

    async def daemon(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read()
        ended.set()
        writer.close()

    server = await asyncio.start_server(daemon, "127.0.0.1", 0)
    try:
        async with serving(echo_env(server.sockets[0].getsockname()[1])) as runtime:
            async with wire(runtime.url) as stream:
                opened = await stream.call("tunnel.open", {"capability": "echo"})
                linger = struct.pack("ii", 1, 0)
                stream.writer.get_extra_info("socket").setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, linger
                )
                stream.writer.transport.abort()
            await asyncio.wait_for(ended.wait(), timeout=5)
    finally:
        server.close()

    assert opened["result"] == {}


@pytest.mark.parametrize("frame", [b"\n", b"\xff\n", b"[]\n"], ids=["json", "encoding", "shape"])
@pytest.mark.parametrize("after_hello", [False, True], ids=["first-frame", "session-frame"])
async def test_malformed_frames_close_only_their_connection_without_a_traceback(
    frame: bytes, *, after_hello: bool, caplog: pytest.LogCaptureFixture
) -> None:
    env = Environment("malformed")
    async with serving(env) as runtime:
        async with wire(runtime.url) as peer:
            if after_hello:
                await peer.call("hello", {"run_id": "malformed"})
            await peer.write(frame)
            assert await peer.read() is None
        async with wire(runtime.url) as healthy:
            response = await healthy.call("hello", {"run_id": "healthy"})
            assert response["result"] == {}

    warnings = [
        record
        for record in caplog.records
        if record.name == "hud.environment.session" and record.levelname == "WARNING"
    ]
    assert len(warnings) == 1
    assert not any(record.exc_info for record in caplog.records)


async def test_a_capability_a_run_adds_is_reachable_only_inside_its_setup(echo_port: int) -> None:
    env = Environment("slots")

    @env.template()
    async def claim():
        slot = Capability(name="slot", protocol="echo", url=f"tcp://127.0.0.1:{echo_port}")
        yield Setup("go", capabilities=[slot])
        yield 1.0

    async with serving(env) as runtime, connect(runtime, "run") as client:
        async with HudTask(env=env.name, id="claim").setup(client) as setup:
            (slot,) = setup.capabilities
            echoed = await round_trip(*slot.address, b"ping")
        with pytest.raises(OSError):
            await round_trip(*slot.address, b"ping")

    assert (echoed, str(slot.env_url)) == (b"ping", f"tcp://127.0.0.1:{echo_port}")


async def test_the_manifest_lists_a_capability_without_its_address_or_credentials() -> None:
    env = Environment("listed")
    url = "http://127.0.0.1:9/mcp?key=secret-in-url"
    env.add_capability(
        MCP(name="tools", url=url, auth_token="secret-token", observations={"calls": "v1"})
    )

    async with serving(env) as runtime, session(runtime.url) as peer:
        listed = await peer.call("manifest")

    assert listed["result"]["capabilities"] == [
        {"name": "tools", "protocol": "mcp", "observations": {"calls": "v1"}}
    ]


async def test_a_template_that_yields_a_frame_dict_is_told_to_yield_a_setup() -> None:
    env = Environment("released-style")

    @env.template()
    async def framed():
        yield {"prompt": "go", "data_files": []}
        yield 1.0

    async with serving(env) as runtime, connect(runtime, "run") as client:
        with pytest.raises(HudProtocolError, match=r"first yielded dict; yield a `hud.Setup`"):
            async with HudTask(env=env.name, id="framed").setup(client):
                pass


Prompt = Annotated[str, Field(json_schema_extra={"x-hud-hint": "prompt"})]


async def test_the_manifest_publishes_each_argument_schema_with_its_authors_hints() -> None:
    env = Environment("hinted")

    @env.template(description="Ask once.")
    async def ask(prompt: Prompt, tries: int = 1):
        yield prompt
        yield 1.0

    async with serving(env) as runtime, session(runtime.url) as peer:
        listed = await peer.call("manifest")

    (task,) = listed["result"]["tasks"]
    assert (task["id"], task["description"]) == ("ask", "Ask once.")
    assert task["args"]["properties"]["prompt"]["x-hud-hint"] == "prompt"
    assert (task["args"]["required"], task["args"]["properties"]["tries"]["default"]) == (
        ["prompt"],
        1,
    )
