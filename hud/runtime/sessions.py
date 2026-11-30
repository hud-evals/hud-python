"""Where a session keeps, in its host, the state a verifier placed elsewhere receives."""

from __future__ import annotations

from pathlib import PurePosixPath

SESSION_STATE_ROOT = PurePosixPath("/runtime/sessions")


def session_dir(session_id: str) -> PurePosixPath:
    """``session_id``'s directory under ``SESSION_STATE_ROOT``; one path component only."""
    if not session_id or session_id in {".", ".."} or "/" in session_id or "\\" in session_id:
        raise ValueError("runtime session id must be a single path component")
    return SESSION_STATE_ROOT / session_id
