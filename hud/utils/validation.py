from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic import ValidationError


def validation_problems(error: ValidationError) -> str:
    """Each invalid field of ``error`` as its key, the problem and the input, on one line."""
    return "; ".join(
        f"{'.'.join(map(str, item['loc']))!r}: {item['msg']}, got {item['input']!r}"
        for item in error.errors()
    )
