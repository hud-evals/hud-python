"""Batching span exporter for the HUD telemetry backend."""

from __future__ import annotations

import atexit
import json
import logging
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, final

import httpx2
from pydantic import AliasChoices, Field, field_validator

from hud.settings import HudSettings
from hud.telemetry.span import (
    PAYLOAD_ATTRIBUTE,
    SCHEMA_ATTRIBUTE,
    TASK_RUN_ID_ATTRIBUTE,
    Span,
    new_span_id,
    normalize_trace_id,
)
from hud.utils.exceptions import HudException
from hud.utils.platform import PlatformClient
from hud.utils.requests import make_request_sync
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from hud.utils.serialization import JsonObject

logger = logging.getLogger(__name__)

# Upload parallelism and batch caps sized for image-heavy rollouts without oversized POSTs.
_UPLOAD_WORKERS = 8
_MAX_BATCH_SPANS = 100
_MAX_BATCH_BYTES = 4 * 1024 * 1024
_FLUSH_INTERVAL = 1.0
_UPLOAD_RETRIES = 2
_UPLOAD_RETRY_DELAY = 0.5
_HTTP_TIMEOUT = httpx2.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0)


_Upload = tuple[str, list[dict[str, Any]], str, str]

_local_lock = threading.Lock()
# Local directories already reported unwritable, so each is warned about once.
_unwritable: set[Path] = set()


def export(
    trace_id: str,
    *,
    name: str,
    schema: str,
    payload: JsonObject,
    started_at: str | None = None,
    ended_at: str | None = None,
    error: str | None = None,
) -> None:
    """Export one schema-tagged record of the trace ``trace_id``; times default to now."""
    now = now_iso()
    export_span(
        Span(
            name=name,
            trace_id=normalize_trace_id(trace_id),
            span_id=new_span_id(),
            start_time=started_at or now,
            end_time=ended_at or now,
            status_code="ERROR" if error else "OK",
            status_message=error,
            attributes={
                SCHEMA_ATTRIBUTE: schema,
                TASK_RUN_ID_ATTRIBUTE: trace_id,
                PAYLOAD_ATTRIBUTE: payload,
            },
        )
    )


@final
class _TelemetrySettings(HudSettings):
    telemetry_enabled: bool = Field(
        default=True,
        description="Upload runs and their traces to the HUD platform",
        validation_alias="HUD_TELEMETRY_ENABLED",
    )
    trace_dir: Path | None = Field(
        default_factory=lambda: Path.home() / ".hud" / "traces",
        description="Directory for local trace files; empty writes none.",
        validation_alias=AliasChoices("HUD_TRACE_DIR", "HUD_TELEMETRY_LOCAL_DIR"),
    )

    @field_validator("trace_dir", mode="before")
    @classmethod
    def _empty_is_off(cls, value: object) -> object:
        return None if value == "" else value

    @property
    def is_reporting(self) -> bool:
        """Whether runs and spans reach the HUD platform: telemetry is on and signed in."""
        return self.telemetry_enabled and PlatformClient.from_settings().api_key is not None


def is_reporting() -> bool:
    """Whether runs and spans reach the HUD platform: telemetry is on and an API key is set."""
    return _TelemetrySettings().is_reporting


def trace_dir() -> Path | None:
    """Where local trace files go, one ``<trace id>.jsonl`` each; ``None`` writes none."""
    return _TelemetrySettings().trace_dir


def export_span(span: Span) -> None:
    """Write a built ``span`` to its local trace file and queue it for the HUD platform.

    The upload needs telemetry on and an API key.
    """
    telemetry = _TelemetrySettings()
    _write_local(span, telemetry.trace_dir)
    if telemetry.is_reporting:
        _UPLOADER.put(span.model_dump(mode="json"))


def _write_local(span: Span, directory: Path | None) -> None:
    """Append ``span`` to its trace's file in ``directory``, when local trace files are on.

    A directory that can't be written is warned about once and doesn't fail the run.
    """
    if directory is None:
        return
    try:
        directory.mkdir(parents=True, exist_ok=True)
        line = span.model_dump_json()
        with _local_lock, (directory / f"{span.trace_id}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as exc:
        with _local_lock:
            first = directory not in _unwritable
            _unwritable.add(directory)
        if first:
            logger.warning("local trace files can't be written to %s: %s", directory, exc)


def flush(timeout: float = 10.0) -> bool:
    """Drain queued spans and wait for their uploads to finish.

    Returns ``False`` if it did not fully drain within ``timeout``.
    """
    return _UPLOADER.flush(timeout)


@final
class _Uploader:
    """Batches queued spans and uploads them per trace, on daemon threads that run for the
    process's life. The intake thread owns the batching state; ``lock`` guards the threads,
    the HTTP client and ``pending``, the count of uploads queued but not yet finished."""

    def __init__(self) -> None:
        self.spans: queue.Queue[dict[str, Any] | threading.Event] = queue.Queue()
        self.uploads: queue.Queue[_Upload] = queue.Queue()
        self.pending = 0
        self.intake: threading.Thread | None = None
        self.client: httpx2.Client | None = None
        self.lock = threading.Lock()
        self.idle = threading.Condition(self.lock)

    def put(self, span: dict[str, Any]) -> None:
        self._start()
        self.spans.put(span)

    def flush(self, timeout: float) -> bool:
        with self.lock:
            intake = self.intake
        if intake is None or not intake.is_alive():
            return True
        deadline = time.monotonic() + timeout
        marker = threading.Event()
        self.spans.put(marker)
        if not marker.wait(max(0.0, deadline - time.monotonic())):
            return False
        with self.idle:
            return self.idle.wait_for(
                lambda: self.pending == 0, max(0.0, deadline - time.monotonic())
            )

    def _start(self) -> None:
        with self.lock:
            if self.intake is not None and self.intake.is_alive():
                return
            self.client = httpx2.Client(
                timeout=_HTTP_TIMEOUT,
                limits=httpx2.Limits(
                    max_connections=_UPLOAD_WORKERS * 2,
                    max_keepalive_connections=_UPLOAD_WORKERS * 2,
                    keepalive_expiry=30.0,
                ),
            )
            # Plain daemon threads, not a ThreadPoolExecutor: executors shut down before
            # atexit handlers run, which would leave the exit flush nothing to upload with.
            for i in range(_UPLOAD_WORKERS):
                threading.Thread(
                    target=self._upload_loop, name=f"hud-telemetry-upload-{i}", daemon=True
                ).start()
            self.intake = threading.Thread(
                target=self._intake, name="hud-telemetry-export", daemon=True
            )
            self.intake.start()

    def _intake(self) -> None:
        batch: list[dict[str, Any]] = []
        nbytes = 0
        while True:
            try:
                item = self.spans.get(timeout=_FLUSH_INTERVAL)
            except queue.Empty:
                batch, nbytes = self._dispatch(batch)
                continue
            if isinstance(item, threading.Event):
                batch, nbytes = self._dispatch(batch)
                item.set()
                continue
            batch.append(item)
            nbytes += _span_bytes(item)
            if len(batch) >= _MAX_BATCH_SPANS or nbytes >= _MAX_BATCH_BYTES:
                batch, nbytes = self._dispatch(batch)

    def _dispatch(self, batch: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Queue one upload per trace in the batch; return an empty batch."""
        platform = PlatformClient.from_settings()
        api_key = platform.api_key
        if not batch or not api_key:
            return [], 0
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for span in batch:
            grouped[span["attributes"][TASK_RUN_ID_ATTRIBUTE]].append(span)
        for task_run_id, spans in grouped.items():
            with self.lock:
                self.pending += 1
            self.uploads.put((task_run_id, spans, platform.telemetry_url, api_key))
        return [], 0

    def _upload_loop(self) -> None:
        while True:
            upload = self.uploads.get()
            try:
                self._upload(*upload)
            finally:
                with self.idle:
                    self.pending -= 1
                    self.idle.notify_all()

    def _upload(
        self, task_run_id: str, spans: list[dict[str, Any]], telemetry_url: str, api_key: str
    ) -> None:
        url = f"{telemetry_url}/trace/{task_run_id}/telemetry-upload"
        try:
            make_request_sync(
                method="POST",
                url=url,
                json={"telemetry": spans},
                api_key=api_key,
                max_retries=_UPLOAD_RETRIES,
                retry_delay=_UPLOAD_RETRY_DELAY,
                client=self.client,
            )
        except HudException as exc:
            logger.warning(
                "telemetry upload failed for trace %s (%d spans): %s", task_run_id, len(spans), exc
            )


_UPLOADER = _Uploader()


def _span_bytes(span: dict[str, Any]) -> int:
    try:
        return len(json.dumps(span, default=str))
    except (TypeError, ValueError):
        return 0


atexit.register(lambda: flush(timeout=30.0))
