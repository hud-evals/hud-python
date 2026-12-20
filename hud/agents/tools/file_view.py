"""Typed file content for agent tools."""

from __future__ import annotations

import base64

from hud.agents.tools.base import tool_err, tool_ok
from hud.types import ImageContent, ToolResult, VideoContent

MP4_BRANDS = frozenset(
    {
        b"isom",
        *(b"iso%d" % n for n in range(2, 10)),
        b"mp41",
        b"mp42",
        b"avc1",
        b"dash",
        b"cmfc",
        b"cmf2",
        b"M4V ",
        b"M4VH",
        b"M4VP",
    }
)


def view_file(data: bytes, *, video: bool = False) -> ToolResult:
    """Identify images, and MP4 videos when ``video``, by signature and keep their bytes."""
    if data[4:8] == b"ftyp" and data[8:12] in MP4_BRANDS:
        if not video:
            return tool_err(
                "Cannot view this file: it is a video, and this agent does not send video."
            )
        encoded = base64.b64encode(data).decode("ascii")
        return ToolResult(content=[VideoContent(type="video", mimeType="video/mp4", data=encoded)])
    mime_type = None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime_type = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime_type = "image/jpeg"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        mime_type = "image/gif"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime_type = "image/webp"
    if mime_type is not None:
        return ToolResult(
            content=[
                ImageContent(
                    type="image", mimeType=mime_type, data=base64.b64encode(data).decode("ascii")
                )
            ]
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return tool_err("Cannot view this file: expected UTF-8 text or an image.")
    if "\x00" in text:
        return tool_err("Cannot view this file: expected UTF-8 text or an image.")
    return tool_ok(text)
