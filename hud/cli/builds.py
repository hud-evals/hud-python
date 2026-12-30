from __future__ import annotations

import asyncio
import json
import re
import tarfile
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlencode
from uuid import UUID

from pydantic import BaseModel
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from hud.utils.platform import PlatformClient

_LEFT_OUT = """
**/__pycache__
**/*.pyc
**/*.pyo
**/.venv
**/venv
**/node_modules
**/.mypy_cache
**/.pytest_cache
**/.ruff_cache
**/.DS_Store
**/Thumbs.db
"""
_NEVER_SENT = """
**/.git
**/.env
**/.env.*
**/*.env
"""


class RegistryEnvironment(BaseModel):
    name: str


class _Upload(BaseModel):
    build_id: str
    upload_url: str


class Build(BaseModel):
    id: str
    registry_id: UUID


class BuildRequest(BaseModel):
    """What to build from an uploaded folder."""

    name: str
    registry_id: str | None
    project_id: str | None
    no_cache: bool
    runtime_provider: Literal["hud", "modal"] | None
    runtime_config: dict[str, Any] | None
    environment_variables: dict[str, str] | None
    build_args: dict[str, str] | None
    build_secrets: dict[str, str] | None


class _BuiltTask(BaseModel, extra="allow"):
    id: str


class _BuiltCapability(BaseModel, extra="allow"):
    name: str


class _Manifest(BaseModel, extra="allow"):
    tasks: list[_BuiltTask] = []
    capabilities: list[_BuiltCapability] = []


class BuildStatus(BaseModel, extra="allow"):
    status: str
    version: int | None = None
    uri: str | None = None
    error_message: str | None = None
    manifest: _Manifest | None = None


def _dockerignore_re(pattern: str) -> re.Pattern[str]:
    out = [r"\A"]
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i) and (i == 0 or pattern[i - 1] == "/"):
            after = i + 2
            if after == len(pattern):
                out.append(".*")
                i = after
                continue
            if pattern[after] == "/":
                out.append("(?:.*/)?")
                i = after + 1
                continue
        char = pattern[i]
        out.append("[^/]*" if char == "*" else "[^/]" if char == "?" else re.escape(char))
        i += 1
    out.append(r"\Z")
    return re.compile("".join(out))


def pack(directory: Path, context: Path) -> None:
    """Archive ``directory`` as ``context``, following its ``.dockerignore``."""
    dockerignore = directory / ".dockerignore"
    own = dockerignore.read_text(encoding="utf-8") if dockerignore.is_file() else ""
    lines = [line.strip() for line in f"{_LEFT_OUT}{own}{_NEVER_SENT}".splitlines()]
    rules = [
        (_dockerignore_re(line.removeprefix("!").strip("/")), not line.startswith("!"))
        for line in lines
        if line and not line.startswith("#")
    ]

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = info.name.split("/")
        paths = ["/".join(parts[:depth]) for depth in range(1, len(parts) + 1)]
        ignored = False
        for pattern, ignores in rules:
            if any(map(pattern.fullmatch, paths)):
                ignored = ignores
        return None if ignored else info

    with tarfile.open(context, "w:gz") as archive:
        for child in directory.iterdir():
            archive.add(child, arcname=child.name, filter=keep)


async def start_build(platform: PlatformClient, context: Path, request: BuildRequest) -> Build:
    """Upload ``context`` and start building it."""
    upload = await platform.post("/builds/upload-url", _Upload)
    stored = await platform.http.put(
        upload.upload_url,
        content=context.read_bytes(),
        headers={"Content-Type": "application/gzip"},
        timeout=300.0,
    )
    stored.raise_for_status()
    asked = request.model_dump(mode="json", exclude_none=True)
    body = {"source": "direct", "build_id": upload.build_id, **asked}
    return await platform.post("/builds/trigger", Build, json=body)


async def log_lines(platform: PlatformClient, build: Build) -> AsyncIterator[str]:
    """The build's log, line by line."""
    query = urlencode({"api_key": platform.settings.require_key()})
    url = platform.url(f"/builds/{build.id}/logs?{query}")
    try:
        async with connect(
            url.replace("http", "ws", 1), ping_interval=30, ping_timeout=10
        ) as stream:
            async for message in stream:
                match json.loads(message):
                    case {"type": "log", "message": str(text), "timestamp": int() | float() as at}:
                        yield f"[{datetime.fromtimestamp(at / 1000):%H:%M:%S}] {text.rstrip()}"
                    case {"type": "log" | "status", "message": str(text)}:
                        yield text.rstrip()
                    case {"type": "complete", "message": str(text)}:
                        yield text
                        return
                    case {"type": "error", "error": error}:
                        yield f"Build error: {error}"
                        return
    except (OSError, WebSocketException) as exc:
        yield f"Build log unavailable: {exc}"


async def wait_for_build(platform: PlatformClient, build: Build) -> BuildStatus:
    """Wait for ``build`` to end."""
    while True:
        status = await platform.get(f"/builds/{build.id}/status", BuildStatus)
        if status.status not in {"IN_PROGRESS", "MIGRATING", "CANCELLING"}:
            return status
        await asyncio.sleep(5)
