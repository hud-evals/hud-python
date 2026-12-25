from __future__ import annotations

import asyncio
from typing import Any

import pytest

from hud import HudTask, Setup, rollout
from hud.environment import HudProtocolError
from hud.environment.client import connect
from hud.types import Runtime, RuntimeConfig, RuntimeLimits
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.control_peer import Action, control_peer
from tests.fixtures.environments import checked
from tests.serving import serving

HELLO: dict[str, Any] = {}
CAPABILITIES: list[dict[str, Any]] = [
    {
        "name": "shell",
        "url": "ssh://agent@environment:22",
        "protocol": "ssh",
        "host_pubkey": "key",
    },
    {"name": "screen-0", "url": "rfb://environment:5900", "protocol": "rfb"},
    {"name": "screen-1", "url": "rfb://environment:5901", "protocol": "rfb"},
    {"name": "custom", "url": "tcp://environment:7000", "protocol": "custom"},
]


def started(capabilities: list[dict[str, Any]]) -> Action:
    return Action(
        "answer", result={**Setup("go").model_dump(mode="json"), "capabilities": capabilities}
    )


def within(seconds: int) -> RuntimeConfig:
    return RuntimeConfig(limits=RuntimeLimits(startup_timeout_s=seconds))


@pytest.mark.parametrize("immediately", [True, False], ids=["on-accept", "during-hello"])
async def test_connect_retries_an_env_that_hangs_up_until_it_answers_hello(
    *,
    immediately: bool,
) -> None:
    not_ready = [Action("hang_up", immediately=immediately)]

    async with (
        control_peer(not_ready, not_ready, [Action("answer", result=HELLO)]) as peer,
        connect(Runtime(peer.url, within(10)), "run"),
    ):
        pass

    assert peer.accepted == 3


async def test_connect_retries_a_port_that_refuses_until_the_env_starts_listening() -> None:
    probe = await asyncio.start_server(lambda reader, writer: None, "127.0.0.1", 0)
    port = probe.sockets[0].getsockname()[1]
    probe.close()
    await probe.wait_closed()

    async def serve_later() -> None:
        await asyncio.sleep(1)
        async with serving(checked(), port=port):
            await asyncio.Event().wait()

    later = asyncio.create_task(serve_later())
    trace = await rollout(
        HudTask(env="checked", id="check"),
        ScriptedAgent("yes"),
        runtime=Runtime(f"tcp://127.0.0.1:{port}", within(10)),
    )
    later.cancel()

    assert trace.reward == 1.0


async def test_an_env_that_keeps_hanging_up_is_given_up_on_at_the_runtimes_startup_timeout() -> (
    None
):
    loop = asyncio.get_running_loop()

    async with control_peer([Action("hang_up")]) as peer:
        started = loop.time()
        with pytest.raises(EOFError, match="the peer closed the stream during 'hello'"):
            async with connect(Runtime(peer.url, within(1)), "run"):
                pass

    assert loop.time() - started < 5


async def test_a_hello_the_env_refuses_closes_the_connection_it_was_sent_on() -> None:
    refused = Action("answer", error={"code": -32000, "message": "not serving sessions"})

    async with control_peer([refused]) as peer:
        with pytest.raises(HudProtocolError) as refusal:
            async with connect(Runtime(peer.url, within(10)), "run"):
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
            connect(Runtime(peer.url), "run") as client,
            HudTask(env="peer", id="task").setup(client) as setup,
        ):
            routed = next(cap for cap in setup.capabilities if cap.name == name)
            reader, writer = await asyncio.open_connection(*routed.address)
            received = await asyncio.wait_for(reader.read(), 10)
            writer.close()
    finally:
        for server in upstreams.values():
            server.close()

    assert (routed.url.scheme, routed.url.host, received) == (scheme, "127.0.0.1", name.encode())


async def test_a_stream_the_env_refuses_ends_the_local_connection() -> None:
    async with (
        control_peer([Action("answer", result=HELLO), started(CAPABILITIES[:1])]) as peer,
        connect(Runtime(peer.url), "run") as client,
        HudTask(env="peer", id="task").setup(client) as setup,
    ):
        local = next(cap for cap in setup.capabilities if cap.name == "shell")
        reader, writer = await asyncio.open_connection(*local.address)
        received = await asyncio.wait_for(reader.read(), 10)
        writer.close()

    assert received == b""
