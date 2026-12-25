from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hud.types.runtime import RuntimeResources


def require_support(resources: RuntimeResources, *, provider: str, supported: set[str]) -> None:
    """Raise naming every resource set that ``provider`` cannot honor; disk is best effort."""
    unsupported = resources.model_dump(exclude_none=True).keys() - supported - {"storage_mb"}
    if unsupported:
        fields = ", ".join(f"runtime_config.resources.{name}" for name in sorted(unsupported))
        raise ValueError(f"{provider} does not support {fields}")
