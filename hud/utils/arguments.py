from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def key_values(pairs: Iterable[str], *, label: str) -> list[tuple[str, str]]:
    """The ``KEY=VALUE`` arguments given to what ``label`` names."""
    values: list[tuple[str, str]] = []
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"{label} expects KEY=VALUE, got {pair!r}")
        values.append((key.strip(), value.strip()))
    return values
