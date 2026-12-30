from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from starlette.websockets import WebSocket

    from hud.types import Provider, Runtime, RuntimeConfig
    from tests.fixtures.services import FakeServices


class Recorded:
    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.ids: list[str] = []

    @asynccontextmanager
    async def __call__(
        self, name: str, config: RuntimeConfig | None, /, **wanted: Any
    ) -> AsyncGenerator[Runtime]:
        async with self.inner(name, config, **wanted) as runtime:
            self.ids.append(runtime.name.rpartition("/")[2])
            yield runtime


SESSIONS = "/runtime/sessions"
SESSION = "/runtime/sessions/{id}"
TUNNEL = "/runtime/tunnels/{id}"


def tunnel(port: int) -> Callable[[WebSocket, dict[str, str]], Awaitable[None]]:

    async def handler(websocket: WebSocket, params: dict[str, str]) -> None:
        del params
        await websocket.accept()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)

        async def upstream() -> None:
            while (message := await websocket.receive())["type"] != "websocket.disconnect":
                writer.write(message.get("bytes") or message.get("text", "").encode())
                await writer.drain()

        async def downstream() -> None:
            while data := await reader.read(65536):
                await websocket.send_bytes(data)

        tasks = [asyncio.create_task(upstream()), asyncio.create_task(downstream())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        with contextlib.suppress(Exception):
            await websocket.close()

    return handler


def host_on_runtime(services: FakeServices, url: str) -> None:
    services.route("runtime", "POST", SESSIONS, json={"id": "sess-1"})
    services.route("runtime", "DELETE", SESSION, json={})
    services.websocket("runtime", TUNNEL, tunnel(int(url.rsplit(":", 1)[1])))


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    return status.stdout.strip().startswith("Z")
