from __future__ import annotations

import hashlib
from pathlib import Path

INPUTS = ("env.py", "tasks.py", "bugs.py", "Dockerfile.hud", "pyproject.toml", "uv.lock")


def snapshot_name(prefix: str = "hud-smoke") -> str:
    digest = hashlib.sha256()
    for name in INPUTS:
        digest.update(Path(name).read_bytes())
    return f"{prefix}-{digest.hexdigest()[:8]}"
