"""Signed out, telemetry off, no local trace files: hud reads these when it is first imported."""

from __future__ import annotations

import os


def pytest_configure() -> None:
    # Empty values win over any ~/.hud/.env.
    os.environ.update(HUD_TELEMETRY_ENABLED="0", HUD_API_KEY="", HUD_TRACE_DIR="")
