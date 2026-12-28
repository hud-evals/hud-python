from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

CONTROL_PORT: Final = 8765
SESSION_STATE_ROOT: Final = PurePosixPath("/runtime/sessions")
PORT_ANNOUNCEMENT: Final = "HUD_SERVE_PORT="


def serve_command(target: str, port: int = CONTROL_PORT) -> str:
    """The shell command that serves the environment ``target`` names on every interface."""
    return f"python -m hud.environment {target} --host 0.0.0.0 --port {port}"


class Servable(Protocol):
    def serve(self, *, host: str, port: int) -> AbstractAsyncContextManager[int]:
        """Serve the control channel on ``host``:``port`` until the block exits; yields the port."""
