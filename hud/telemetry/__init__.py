"""HUD telemetry: OTel-shaped spans and batched export.

``is_reporting`` and ``trace_dir`` are where runs and spans go, the one reading of the
telemetry settings for every other part of the SDK.
"""

from __future__ import annotations

from hud.telemetry.exporter import flush, is_reporting, trace_dir

__all__ = [
    "flush",
    "is_reporting",
    "trace_dir",
]
