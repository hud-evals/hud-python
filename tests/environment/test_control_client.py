"""The control channel's client side: ``Runtime.connect`` and ``HudClient`` against a
scripted peer that answers each connection and records every frame it receives.
"""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

import pytest

from hud.environment import HudProtocolError
from hud.environment.client import connect
from hud.runtime import Runtime
from tests.fixtures.control_peer import Action, control_peer

HELLO = {"session_id": "s-1", "env": {"name": "stub", "version": "1.0"}, "bindings": []}
BINDINGS = [
    {"name": "shell", "protocol": "ssh", "url": "ssh://agent@environment:22"},
    {"name": "screen-0", "protocol": "rfb", "url": "rfb://environment:5900"},
    {"name": "screen-1", "protocol": "rfb", "url": "rfb://environment:5901"},
    {"name": "custom", "protocol": "custom", "url": "tcp://environment:7000"},
]
# The reply of an image built on a released SDK to tasks.start.
STARTED = Action("answer", result={"prompt": "go"})


@pytest.mark.parametrize("immediately", [True, False], ids=["on-accept", "during-hello"])
async def test_connect_retries_an_env_that_hangs_up_until_it_answers_hello(
    immediately: bool,
) -> None:
    not_ready = [Action("hang_up", immediately=immediately)]

    async with (
        control_peer(not_ready, not_ready, [Action("answer", result=HELLO)]) as peer,
        connect(Runtime(peer.url, ready_timeout=10)) as client,
    ):
        assert client.session_id == "s-1"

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
        session_id = client.session_id
    server = await later
    server.close()

    assert session_id == "s-1"


async def test_an_env_that_keeps_hanging_up_is_given_up_on_at_the_runtimes_ready_timeout() -> None:
    loop = asyncio.get_running_loop()

    async with control_peer([Action("hang_up")]) as peer:
        started = loop.time()
        with pytest.raises(EOFError, match="env closed connection during 'hello'"):
            async with connect(Runtime(peer.url, ready_timeout=0.3)):
                pass

    assert loop.time() - started < 5


@pytest.mark.parametrize(
    ("name", "scheme"),
    [("shell", "ssh"), ("screen-1", "rfb")],
    ids=["only-of-its-protocol", "second-of-its-protocol"],
)
async def test_each_binding_resolves_to_its_own_local_tunnel(name: str, scheme: str) -> None:
    async def announcer(name: str) -> asyncio.Server:
        async def announce(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            writer.write(name.encode())
            await writer.drain()
            writer.close()

        return await asyncio.start_server(announce, "127.0.0.1", 0)

    upstreams = {binding["name"]: await announcer(binding["name"]) for binding in BINDINGS}
    try:
        async with (
            control_peer(
                [Action("answer", result={**HELLO, "bindings": BINDINGS}), STARTED],
                upstreams={
                    name: ("127.0.0.1", server.sockets[0].getsockname()[1])
                    for name, server in upstreams.items()
                },
            ) as peer,
            connect(Runtime(peer.url)) as client,
            client.setup("task", {}) as setup,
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
        control_peer(
            [Action("answer", result={**HELLO, "bindings": BINDINGS[:1]}), STARTED]
        ) as peer,
        connect(Runtime(peer.url)) as client,
        client.setup("task", {}) as setup,
    ):
        local = urlsplit(next(cap for cap in setup.capabilities if cap.name == "shell").url)
        reader, writer = await asyncio.open_connection(local.hostname, local.port)
        received = await asyncio.wait_for(reader.read(), 10)
        writer.close()

    assert received == b""


@pytest.mark.parametrize(
    ("frame", "prompt", "params"),
    [
        ({"prompt": "go"}, [("user", "go")], {}),
        ({"prompt": None}, [("user", "")], {}),
        (
            {"prompt": [{"role": "assistant", "content": "earlier"}, "now"]},
            [("assistant", "earlier"), ("user", "now")],
            {},
        ),
        (
            {"prompt": "pick", "bindings": {"shell": {"token": "slot-7"}}},
            [("user", "pick")],
            {"token": "slot-7"},
        ),
        (
            {"prompt": "read", "data_files": [{"path": "files/a.pdf", "file_id": "f"}]},
            [("user", "read")],
            {},
        ),
    ],
    ids=["text", "none", "turns", "bindings-refine", "data-files-dropped"],
)
async def test_a_released_images_start_frame_still_sets_up_the_run(
    frame: dict[str, object], prompt: list[tuple[str, str]], params: dict[str, object]
) -> None:
    hello = Action("answer", result={**HELLO, "bindings": BINDINGS[:1]})
    async with (
        control_peer([hello, Action("answer", result=frame)]) as peer,
        connect(Runtime(peer.url)) as client,
        client.setup("task", {}) as setup,
    ):
        turns = [(m.role, getattr(m.content, "text", None)) for m in setup.prompt]
        (shell,) = setup.capabilities

    assert (turns, shell.params, shell.env_url) == (prompt, params, BINDINGS[0]["url"])


@pytest.mark.parametrize(
    ("frame", "refusal"),
    [
        (
            {"prompt": "pick", "bindings": {"robot": {"token": "slot-7"}}},
            r"binds unknown capabilities \['robot'\]",
        ),
        (
            {"prompt": "pick", "robot": {"token": "slot-7"}},
            r"frame keys \['robot'\] are not part of a start frame",
        ),
    ],
    ids=["unknown-binding", "unread-key"],
)
async def test_a_released_frame_the_run_cannot_honor_is_refused(
    frame: dict[str, object], refusal: str
) -> None:
    hello = Action("answer", result={**HELLO, "bindings": BINDINGS[:1]})
    async with (
        control_peer([hello, Action("answer", result=frame)]) as peer,
        connect(Runtime(peer.url)) as client,
    ):
        with pytest.raises(HudProtocolError, match=refusal):
            async with client.setup("task", {}):
                pass
