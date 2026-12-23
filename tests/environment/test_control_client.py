from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

import pytest

from hud import HudTask, Setup
from hud.environment import HudProtocolError
from hud.environment.client import connect
from hud.runtimes import Runtime
from tests.conftest import eventually
from tests.fixtures.control_peer import Action, control_peer

HELLO = {"session_id": "s-1"}
CAPABILITIES = [
    {"name": "shell", "protocol": "ssh", "url": "ssh://agent@environment:22"},
    {"name": "screen-0", "protocol": "rfb", "url": "rfb://environment:5900"},
    {"name": "screen-1", "protocol": "rfb", "url": "rfb://environment:5901"},
    {"name": "custom", "protocol": "custom", "url": "tcp://environment:7000"},
]


def started(capabilities: list[dict[str, str]]) -> Action:
    return Action(
        "answer", result={**Setup("go").model_dump(mode="json"), "capabilities": capabilities}
    )


@pytest.mark.parametrize("immediately", [True, False], ids=["on-accept", "during-hello"])
async def test_connect_retries_an_env_that_hangs_up_until_it_answers_hello(
    immediately: bool,
) -> None:
    not_ready = [Action("hang_up", immediately=immediately)]

    async with (
        control_peer(not_ready, not_ready, [Action("answer", result=HELLO)]) as peer,
        connect(Runtime(peer.url, ready_timeout=10)) as client,
    ):
        assert client.id == "s-1"

    assert peer.accepted == 3


async def test_connect_retries_a_port_that_refuses_until_the_env_starts_listening() -> None:
    probe = await asyncio.start_server(lambda reader, writer: None, "127.0.0.1", 0)
    port = probe.sockets[0].getsockname()[1]
    probe.close()
    await probe.wait_closed()

    async def hello(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request = json.loads(await reader.readline())
        writer.write(
            json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": HELLO}).encode() + b"\n"
        )
        await writer.drain()
        await reader.read()

    async def listen_later() -> asyncio.Server:
        await asyncio.sleep(1)
        return await asyncio.start_server(hello, "127.0.0.1", port)

    later = asyncio.create_task(listen_later())
    async with connect(Runtime(f"tcp://127.0.0.1:{port}", ready_timeout=10)) as client:
        session_id = client.id
    server = await later
    server.close()

    assert session_id == "s-1"


async def test_an_env_that_keeps_hanging_up_is_given_up_on_at_the_runtimes_ready_timeout() -> None:
    loop = asyncio.get_running_loop()

    async with control_peer([Action("hang_up")]) as peer:
        started = loop.time()
        with pytest.raises(EOFError, match="the peer closed the stream during 'hello'"):
            async with connect(Runtime(peer.url, ready_timeout=0.3)):
                pass

    assert loop.time() - started < 5


async def test_a_hello_the_env_refuses_closes_the_connection_it_was_sent_on() -> None:
    refused = Action("answer", error={"code": -32000, "message": "not serving sessions"})

    async with control_peer([refused]) as peer:
        with pytest.raises(HudProtocolError) as refusal:
            async with connect(Runtime(peer.url, ready_timeout=10)):
                pass
        await eventually(lambda: not peer.handlers, within=5)

    assert refusal.value.message == "not serving sessions"


@pytest.mark.parametrize(
    ("name", "scheme"),
    [("shell", "ssh"), ("screen-1", "rfb")],
    ids=["only-of-its-protocol", "second-of-its-protocol"],
)
async def test_each_capability_resolves_to_its_own_local_tunnel(name: str, scheme: str) -> None:
    async def announcer(name: str) -> asyncio.Server:
        async def announce(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            writer.write(name.encode())
            await writer.drain()
            writer.close()

        return await asyncio.start_server(announce, "127.0.0.1", 0)

    upstreams = {cap["name"]: await announcer(cap["name"]) for cap in CAPABILITIES}
    try:
        async with (
            control_peer(
                [Action("answer", result=HELLO), started(CAPABILITIES)],
                upstreams={
                    name: ("127.0.0.1", server.sockets[0].getsockname()[1])
                    for name, server in upstreams.items()
                },
            ) as peer,
            connect(Runtime(peer.url)) as client,
            client.setup(HudTask(env="peer", id="task")) as setup,
        ):
            url = urlsplit(next(cap for cap in setup.capabilities if cap.name == name).url)
            reader, writer = await asyncio.open_connection(url.hostname, url.port)
            received = await asyncio.wait_for(reader.read(), 10)
            writer.close()
    finally:
        for server in upstreams.values():
            server.close()

    assert (url.scheme, url.hostname, received) == (scheme, "127.0.0.1", name.encode())


async def test_a_stream_the_env_refuses_ends_the_local_connection() -> None:
    async with (
        control_peer([Action("answer", result=HELLO), started(CAPABILITIES[:1])]) as peer,
        connect(Runtime(peer.url)) as client,
        client.setup(HudTask(env="peer", id="task")) as setup,
    ):
        local = urlsplit(next(cap for cap in setup.capabilities if cap.name == "shell").url)
        reader, writer = await asyncio.open_connection(local.hostname, local.port)
        received = await asyncio.wait_for(reader.read(), 10)
        writer.close()

    assert received == b""
