from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

import httpx2
from pydantic import AliasPath, BaseModel, ConfigDict, Field

from hud.utils.exceptions import HudError, HudNetworkError, HudRequestError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path
    from typing import BinaryIO

    from hud.utils.platform import PlatformClient


_TRANSFER_TIMEOUT = httpx2.Timeout(30.0, read=600.0, write=600.0)
_CHUNK_BYTES = 1024 * 1024

ImportStatus = Literal[
    "queued",
    "starting",
    "running",
    "cancelling",
    "completed",
    "stopped",
    "failed",
    "cancelled",
]
LIVE_STATUSES: frozenset[ImportStatus] = frozenset({"queued", "starting", "running", "cancelling"})


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ImportFormat(_Record):
    format: str
    title: str
    description: str | None = None
    max_input_bytes: int


class _Formats(_Record):
    formats: list[ImportFormat]


class _Reservation(_Record):
    file_id: str = Field(validation_alias=AliasPath("file", "id"))
    upload_url: str


class ImportFile(_Record):
    id: str
    filename: str
    size_bytes: int


class Import(_Record):
    id: str
    format: str
    taskset_id: str
    file: ImportFile
    status: ImportStatus
    summary: str | None = None
    metrics: dict[str, float] | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    @property
    def ended(self) -> bool:
        return self.status not in LIVE_STATUSES

    @property
    def publishes_report(self) -> bool:
        return self.status in {"completed", "stopped"}


class _ImportPage(_Record):
    imports: list[Import]
    total: int


async def list_formats(platform: PlatformClient) -> list[ImportFormat]:
    return (await platform.get("/imports/formats", _Formats)).formats


async def upload_bundle(
    platform: PlatformClient,
    path: Path,
    *,
    format: str,
    content_type: str,
    on_progress: Callable[[int], None] | None = None,
) -> str:
    """Store a local bundle in the caller's data store and return its file id once ready."""
    size = path.stat().st_size
    reserved = await platform.post(
        "/imports/uploads",
        _Reservation,
        json={
            "format": format,
            "filename": path.name,
            "size_bytes": size,
            "content_type": content_type,
        },
    )
    file_id = reserved.file_id
    try:
        with path.open("rb") as stream:
            response = await platform.http.put(
                reserved.upload_url,
                content=_chunks(stream, on_progress),
                headers={"Content-Type": content_type, "Content-Length": str(size)},
                timeout=_TRANSFER_TIMEOUT,
            )
        if response.is_error:
            raise HudNetworkError(f"Storage refused the upload: HTTP {response.status_code}")
        await platform.post(f"/data/{file_id}/complete", object)
    except BaseException as exc:
        try:
            await platform.delete(f"/data/{file_id}")
        except HudError as cleanup:
            exc.add_note(f"The reserved data file {file_id} could not be deleted: {cleanup}")
        raise
    return file_id


async def start_import(
    platform: PlatformClient, *, format: str, file_id: str, taskset_id: str
) -> Import:
    """Import an uploaded bundle into a taskset the caller can edit."""
    return await platform.post(
        "/imports",
        Import,
        json={"format": format, "file_id": file_id, "taskset_id": taskset_id},
    )


async def get_import(platform: PlatformClient, import_id: str) -> Import:
    return await platform.get(f"/imports/{import_id}", Import)


async def list_imports(
    platform: PlatformClient,
    *,
    format: str | None = None,
    taskset_id: str | None = None,
    limit: int = 50,
) -> tuple[list[Import], int]:
    """The caller's imports, newest first, and how many there are in total."""
    params: dict[str, Any] = {"limit": limit}
    if format is not None:
        params["format"] = format
    if taskset_id is not None:
        params["taskset_id"] = taskset_id
    page = await platform.get("/imports", _ImportPage, params=params)
    return page.imports, page.total


async def cancel_import(platform: PlatformClient, import_id: str) -> Import:
    """Request cancellation of an import; one that has ended is returned unchanged."""
    return await platform.post(f"/imports/{import_id}/cancel", Import)


async def get_report[T](platform: PlatformClient, import_id: str, reply: type[T]) -> T | None:
    """The report an import published, parsed as ``reply``; None when it published none."""
    try:
        return await platform.get(f"/imports/{import_id}/report", reply)
    except HudRequestError as exc:
        if exc.status_code == 404:
            return None
        raise


async def wait_for_import(
    platform: PlatformClient,
    import_id: str,
    *,
    poll_seconds: float = 3.0,
    on_update: Callable[[Import], None] | None = None,
) -> Import:
    while True:
        imported = await get_import(platform, import_id)
        if on_update is not None:
            on_update(imported)
        if imported.ended:
            return imported
        await asyncio.sleep(poll_seconds)


async def _chunks(
    stream: BinaryIO, on_progress: Callable[[int], None] | None
) -> AsyncIterator[bytes]:
    while chunk := stream.read(_CHUNK_BYTES):
        yield chunk
        if on_progress is not None:
            on_progress(len(chunk))
