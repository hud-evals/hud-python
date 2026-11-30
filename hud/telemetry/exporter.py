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

# Upload threads, sized for image-heavy rollouts.
_UPLOAD_WORKERS = 8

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
    # A local directory that can't be written is warned about once and doesn't fail the run.
    if (directory := telemetry.trace_dir) is not None:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            line = span.model_dump_json()
            trace_file = directory / f"{span.trace_id}.jsonl"
            with _local_lock, trace_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as exc:
            with _local_lock:
                first = directory not in _unwritable
                _unwritable.add(directory)
            if first:
                logger.warning("local trace files can't be written to %s: %s", directory, exc)
    if telemetry.is_reporting:
        _UPLOADER.put(span.model_dump(mode="json"))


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
        # Each a trace's spans with where they go: (task run id, spans, telemetry URL, key).
        self.uploads: queue.Queue[tuple[str, list[dict[str, Any]], str, str]] = queue.Queue()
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
                timeout=httpx2.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0),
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
                    target=self._upload, name=f"hud-telemetry-upload-{i}", daemon=True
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
                item = self.spans.get(timeout=1.0)
            except queue.Empty:
                batch, nbytes = self._dispatch(batch)
                continue
            if isinstance(item, threading.Event):
                batch, nbytes = self._dispatch(batch)
                item.set()
                continue
            batch.append(item)
            # Spans are already JSON-ready; batches stop at 100 spans or 4 MiB so no POST grows
            # oversized.
            nbytes += len(json.dumps(item))
            if len(batch) >= 100 or nbytes >= 4 * 1024 * 1024:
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

    def _upload(self) -> None:
        """Post queued uploads, one trace's spans each, for the process's life."""
        while True:
            task_run_id, spans, telemetry_url, api_key = self.uploads.get()
            try:
                make_request_sync(
                    method="POST",
                    url=f"{telemetry_url}/trace/{task_run_id}/telemetry-upload",
                    json={"telemetry": spans},
                    api_key=api_key,
                    max_retries=2,
                    retry_delay=0.5,
                    client=self.client,
                )
            except HudException as exc:
                logger.warning(
                    "telemetry upload failed for trace %s (%d spans): %s",
                    task_run_id,
                    len(spans),
                    exc,
                )
            finally:
                with self.idle:
                    self.pending -= 1
                    self.idle.notify_all()


_UPLOADER = _Uploader()


atexit.register(lambda: flush(timeout=30.0))
