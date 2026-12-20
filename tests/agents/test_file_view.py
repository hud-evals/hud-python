from __future__ import annotations

import base64

import pytest

from hud.agents.tools.file_view import view_file
from hud.types import ImageContent, TextContent, VideoContent

MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 16
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def test_an_agent_that_sends_video_views_an_mp4_as_video() -> None:
    result = view_file(MP4, video=True)

    [block] = result.content
    assert isinstance(block, VideoContent)
    assert block.mimeType == "video/mp4"
    assert base64.b64decode(block.data) == MP4


@pytest.mark.parametrize("brand", [b"iso6", b"cmf2", b"M4V ", b"M4VP"])
def test_other_mp4_brands_are_video(brand: bytes) -> None:
    [block] = view_file(MP4[:8] + brand + MP4[12:], video=True).content

    assert isinstance(block, VideoContent)


def test_an_agent_without_video_is_told_the_file_is_a_video() -> None:
    result = view_file(MP4)

    [block] = result.content
    assert result.isError
    assert isinstance(block, TextContent)
    assert "video" in block.text


def test_an_image_is_still_an_image() -> None:
    [block] = view_file(PNG, video=True).content

    assert isinstance(block, ImageContent)


@pytest.mark.parametrize("brand", [b"heic", b"avif", b"M4A ", b"qt  "])
def test_other_iso_media_files_are_not_mp4_video(brand: bytes) -> None:
    data = b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00mp42isom" + b"\x00" * 16

    result = view_file(data, video=True)

    assert result.isError
    assert not any(isinstance(block, VideoContent) for block in result.content)
