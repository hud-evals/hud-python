from __future__ import annotations

import pytest

from hud.agents.tools.file_view import view_file
from hud.types import ImageContent, TextContent, VideoContent


def iso_media(brand: bytes) -> bytes:
    return b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x02\x00isomiso2" + b"\x00" * 16


@pytest.mark.parametrize(
    ("data", "video", "shown"),
    [
        (iso_media(b"isom"), True, VideoContent),
        (iso_media(b"cmf2"), True, VideoContent),
        (iso_media(b"M4V "), True, VideoContent),
        (iso_media(b"isom"), False, TextContent),
        (iso_media(b"heic"), True, TextContent),
        (iso_media(b"M4A "), True, TextContent),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, True, ImageContent),
    ],
)
def test_an_mp4_is_video_only_to_an_agent_that_sends_video(
    data: bytes, video: bool, shown: type
) -> None:
    result = view_file(data, video=video)

    [block] = result.content
    assert isinstance(block, shown)
    assert result.isError == (shown is TextContent)
    assert "_meta" not in result.model_dump(mode="json")["content"][0]
