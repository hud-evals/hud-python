"""HUD control-channel client: ``connect``, ``HudClient``, ``Manifest``, ``HudProtocolError``, and
``register_client`` for capability clients of new protocols.

hud v0.7.0 removes this package; each name warns when code outside ``hud`` imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud.utils.deprecation import resolve_retired, served_from

if TYPE_CHECKING:
    from .client import HudClient, HudProtocolError, Manifest, connect, register_client

__all__ = [
    "HudClient",
    "HudProtocolError",
    "Manifest",
    "connect",
    "register_client",
]

_RETIRED = {
    **served_from(
        "hud.clients.client",
        "HudClient",
        "connect",
        instead="import it from `hud.environment.client` there",
    ),
    **served_from(
        "hud.clients.client",
        "HudProtocolError",
        instead="import it from `hud.environment` there, where it takes `(message, *, code=)`",
    ),
    **served_from(
        "hud.clients.client",
        "Manifest",
        instead="use `async with client.setup(task_id, args) as setup:` and read "
        "`setup.capabilities` there",
    ),
    **served_from(
        "hud.clients.client",
        "register_client",
        instead="there is no client registry there; subclass `CapabilityClient`, take "
        "`Capability[MyClient]` on the agent's `__call__` and open it with `MyClient.open(cap)`",
    ),
}


def __getattr__(name: str) -> Any:
    return resolve_retired(__name__, name, _RETIRED, outside_hud=True)
