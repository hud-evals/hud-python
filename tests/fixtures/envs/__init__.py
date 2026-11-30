"""Fixture environments: each reward is 1 only when the path it names worked."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent


def source(name: str) -> Path:
    path = HERE / f"{name}.py"
    assert path.is_file(), path
    return path
