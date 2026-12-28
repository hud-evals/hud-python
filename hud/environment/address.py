from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import socket
import ssl
import uuid
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx2
import websockets
from websockets.exceptions import ConnectionClosedOK, InvalidStatus, WebSocketException

from hud.telemetry import is_reporting
from hud.telemetry.context import get_current_trace_id
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from hud.types.runtime import RuntimeConfig, Streams

logger = logging.getLogger("hud.environment.address")

_CARRIERS: set[asyncio.Task[None]] = set()


@contextlib.asynccontextmanager
async def served(
    address: str, env: str, config: RuntimeConfig | None
) -> AsyncGenerator[Callable[[], Awaitable[Streams]]]:
    """Yield what dials ``env`` at ``address``: ``tcp`` or ``tls``, or ``hud`` for the platform."""
    parts = urlsplit(address)
    host, port = parts.hostname or "", parts.port
    match parts.scheme:
        case "tcp" if port:
            yield partial(asyncio.open_connection, host, port)
        case "tls":
            context = ssl.create_default_context()
            yield partial(asyncio.open_connection, host, port or 443, ssl=context)
        case "" if address == "hud":
            async with _leased(env, config) as dial:
                yield dial
        case _:
            raise ValueError(
                f"environment {env!r} needs an address tcp://host:port, tls://host or hud"
            )


@contextlib.asynccontextmanager
async def _leased(
    env: str, config: RuntimeConfig | None
) -> AsyncGenerator[Callable[[], Awaitable[Streams]]]:
    settings = config.model_dump(exclude_none=True, exclude_defaults=True) if config else {}
    settings = {name: value for name, value in settings.items() if name not in ("image", "compose")}
    if refused := settings.keys() - {"resources"} | settings.get("resources", {}).keys() & {
        "gpu",
        "os",
        "tpu",
    }:
        raise ValueError(
            f"environment {env!r} is already deployed on HUD, so this task's runtime_config "
            f"cannot set {', '.join(sorted(refused))}; run it on a provider that makes a runtime"
        )
    if settings:
        logger.warning("%r is already deployed on HUD; its own resources apply", env)
    platform = PlatformClient.from_settings()
    headers = {"Authorization": f"Bearer {platform.require_key()}"}
    runtime_url = platform.runtime_url
    payload = {"environment": env}
    trace_id = get_current_trace_id()
    if trace_id is not None and is_reporting():
        with contextlib.suppress(ValueError):
            payload["trace_id"] = str(uuid.UUID(trace_id))
    async with httpx2.AsyncClient(headers=headers, timeout=30.0) as client:
        resp = await client.post(f"{runtime_url}/runtime/sessions", json=payload)
    if resp.is_error:
        try:
            error = resp.json()
        except ValueError:
            error = None
        detail = error.get("detail") if isinstance(error, dict) else None
        raise httpx2.HTTPStatusError(
            f"HUD runtime refused a session for environment {env!r} "
            f"({resp.status_code}): {detail if isinstance(detail, str) else resp.text}",
            request=resp.request,
            response=resp,
        )
    session_id = resp.json().get("id")
    if not isinstance(session_id, str):
        raise RuntimeError("Runtime gateway did not return a session id")
    try:
        tunnel_url = re.sub(r"^http", "ws", runtime_url)
        yield partial(_websocket, f"{tunnel_url}/runtime/tunnels/{session_id}", headers)
    finally:
        async with httpx2.AsyncClient(headers=headers, timeout=15.0) as client:
            try:
                ended = await client.delete(f"{runtime_url}/runtime/sessions/{session_id}")
                ended.raise_for_status()
            except httpx2.HTTPError as exc:
                logger.warning("HUD session %s may keep running: %s", session_id, exc)


async def _websocket(url: str, headers: dict[str, str]) -> Streams:
    try:
        websocket = await websockets.connect(url, additional_headers=headers, max_size=None)
    except InvalidStatus as exc:
        if exc.response.status_code >= 500:
            raise ConnectionRefusedError(str(exc)) from exc
        raise
    local, remote = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=local)
    remote_reader, remote_writer = await asyncio.open_connection(sock=remote)
    carrier = asyncio.create_task(_carry(remote_reader, remote_writer, websocket))
    _CARRIERS.add(carrier)
    carrier.add_done_callback(_CARRIERS.discard)
    return reader, writer


async def _carry(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, websocket: Any
) -> None:

    async def tcp_to_ws() -> None:
        while data := await reader.read(65536):
            await websocket.send(data)

    async def ws_to_tcp() -> None:
        async for message in websocket:
            data = message.encode("utf-8") if isinstance(message, str) else message
            writer.write(data)
            await writer.drain()

    tasks = [asyncio.create_task(tcp_to_ws()), asyncio.create_task(ws_to_tcp())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        done_results = await asyncio.gather(*done, return_exceptions=True)
        await asyncio.gather(*pending, return_exceptions=True)
        for result in done_results:
            if isinstance(result, BaseException) and not isinstance(result, ConnectionClosedOK):
                raise result
    except (OSError, EOFError, WebSocketException) as exc:
        logger.warning("control WebSocket ended: %s", exc)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await websocket.close()
        writer.close()
