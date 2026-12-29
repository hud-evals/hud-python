from __future__ import annotations

import asyncio
import atexit
import json
import logging
import socket
import threading
from collections import defaultdict
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, final

import httpx2
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

from hud.telemetry.span import (
    PAYLOAD_ATTRIBUTE,
    SCHEMA_ATTRIBUTE,
    TASK_RUN_ID_ATTRIBUTE,
    Span,
    new_span_id,
    normalize_trace_id,
)
from hud.utils.exceptions import HudError
from hud.utils.platform import PlatformClient, PlatformSettings

if TYPE_CHECKING:
    from hud.types.trace import Observation

logger = logging.getLogger(__name__)

_CONCURRENT_UPLOADS = 8
_BATCH_MAX_SPANS = 100
_BATCH_MAX_BYTES = 4 * 1024 * 1024

_lock = threading.Lock()


@final
class _TelemetrySettings(BaseSettings):
    telemetry_enabled: bool = Field(
        default=True,
        description="Upload runs and their traces to the HUD platform",
        validation_alias="HUD_TELEMETRY_ENABLED",
    )
    trace_dir: Path | None = Field(
        default_factory=lambda: Path.home() / ".hud" / "traces",
        description="Directory for local trace files; empty writes none.",
        validation_alias="HUD_TRACE_DIR",
    )

    @field_validator("trace_dir", mode="before")
    @classmethod
    def _empty_is_off(cls, value: object) -> object:
        return None if value == "" else value


def is_reporting() -> bool:
    """Whether runs and spans reach the HUD platform: telemetry is on and an API key is set."""
    enabled = _TelemetrySettings().telemetry_enabled
    return enabled and PlatformSettings().api_key is not None


def trace_dir() -> Path | None:
    """Where local trace files go, one ``<trace id>.jsonl`` each; ``None`` writes none."""
    return _TelemetrySettings().trace_dir


def export(trace_id: str, observation: Observation) -> None:
    """Export ``observation`` as a span of the trace ``trace_id``; one with no end ends now."""
    span = Span(
        name=observation.name,
        trace_id=normalize_trace_id(trace_id),
        span_id=new_span_id(),
        start_time=observation.started_at,
        end_time=observation.ended_at or datetime.now(UTC),
        status_code="ERROR" if observation.error else "OK",
        status_message=observation.error,
        attributes={
            SCHEMA_ATTRIBUTE: observation.schema,
            TASK_RUN_ID_ATTRIBUTE: trace_id,
            PAYLOAD_ATTRIBUTE: observation.payload,
        },
    )
    if (directory := trace_dir()) is not None:
        _write(span, directory)
    if is_reporting():
        row = span.model_dump(mode="json")
        with _lock:
            uploader = _Uploader.current
            if uploader is None or not uploader.is_alive():
                uploader = _Uploader.current = _Uploader()
            uploader.loop.call_soon_threadsafe(uploader.take, row)


def flush(timeout: float = 10.0) -> bool:
    uploader = _Uploader.current
    if uploader is None or not uploader.is_alive():
        return True
    try:
        asyncio.run_coroutine_threadsafe(uploader.drain(), uploader.loop).result(timeout)
    except TimeoutError:
        return False
    return True


atexit.register(flush, timeout=30.0)


def _write(span: Span, directory: Path) -> None:
    line = span.model_dump_json()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with _lock, (directory / f"{span.trace_id}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as exc:
        _warn_unwritable(directory, exc.strerror)


@cache
def _warn_unwritable(directory: Path, reason: str | None) -> None:
    logger.warning("local trace files can't be written to %s: %s", directory, reason)


class _ExitSafeLoop(asyncio.SelectorEventLoop):
    async def getaddrinfo(
        self, host: bytes | str | None, port: bytes | str | int | None, **hints: int
    ) -> list[Any]:
        return socket.getaddrinfo(host, port, **hints)


@final
class _Uploader(threading.Thread):
    current: ClassVar[_Uploader | None] = None

    def __init__(self) -> None:
        super().__init__(name="hud-telemetry-export", daemon=True)
        self.loop = _ExitSafeLoop()
        self.http = PlatformClient().http
        self.http.timeout = httpx2.Timeout(60.0, connect=10.0)
        self.batch: list[dict[str, Any]] = []
        self.batch_bytes = 0
        self.uploads: set[asyncio.Task[None]] = set()
        self.slots = asyncio.Semaphore(_CONCURRENT_UPLOADS)
        self.start()

    def run(self) -> None:
        self.loop.run_forever()

    def take(self, span: dict[str, Any]) -> None:
        if not self.batch:
            self.loop.call_later(1.0, self._send)
        self.batch.append(span)
        self.batch_bytes += len(json.dumps(span))
        if len(self.batch) >= _BATCH_MAX_SPANS or self.batch_bytes >= _BATCH_MAX_BYTES:
            self._send()

    async def drain(self) -> None:
        self._send()
        if self.uploads:
            await asyncio.wait(self.uploads)

    def _send(self) -> None:
        by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for span in self.batch:
            by_run[span["attributes"][TASK_RUN_ID_ATTRIBUTE]].append(span)
        self.batch, self.batch_bytes = [], 0
        for task_run_id, spans in by_run.items():
            upload = self.loop.create_task(self._upload(task_run_id, spans))
            self.uploads.add(upload)
            upload.add_done_callback(self.uploads.discard)

    async def _upload(self, task_run_id: str, spans: list[dict[str, Any]]) -> None:
        platform = PlatformClient(http=self.http)
        url = f"{platform.settings.telemetry_url}/trace/{task_run_id}/telemetry-upload"
        async with self.slots:
            try:
                await platform.post(url, object, json={"telemetry": spans})
            except HudError as exc:
                logger.warning(
                    "telemetry upload failed for trace %s (%d spans): %s",
                    task_run_id,
                    len(spans),
                    exc,
                )
