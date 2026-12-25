from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import struct
import zlib
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal, Self

from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives.ciphers import Cipher, modes
from keysymdef import keysymdef
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from hud.types.capability import Capability

from .base import opened

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from contextlib import AbstractAsyncContextManager

LOGGER = logging.getLogger("hud.capabilities.rfb")

_KEYSYMS: dict[str, int] = {name: code for name, code, _ in keysymdef}
_KEYSYMS.update((chr(char), code) for _, code, char in keysymdef if char)
_KEYSYMS.update({"\n": _KEYSYMS["Return"], "\r": _KEYSYMS["Return"], "\t": _KEYSYMS["Tab"]})


class ScreenshotEncoding(BaseModel):
    """How a screen's image is sent; ``quality`` applies to WebP."""

    model_config = ConfigDict(frozen=True)

    mime_type: Literal["image/png", "image/webp"] = "image/webp"
    quality: int = Field(default=85, ge=0, le=100)


@dataclass
class _Session:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    width: int
    height: int
    inflate: Callable[[bytes], bytes]


async def _read_text(reader: asyncio.StreamReader) -> str:
    (length,) = struct.unpack(">I", await reader.readexactly(4))
    return (await reader.readexactly(length)).decode("utf-8", errors="replace")


async def _open(capability: RFB) -> _Session:
    password = capability.password
    reader, writer = await asyncio.open_connection(*capability.address)
    try:
        greeting = await reader.readline()
        if not greeting.startswith(b"RFB "):
            raise ConnectionError(f"{capability.url} is not a VNC server (it sent {greeting!r})")
        writer.write(b"RFB 003.008\n")
        (count,) = await reader.readexactly(1)
        offered = set(await reader.readexactly(count))
        if not offered:
            raise ConnectionError(
                f"the VNC server refused the connection: {await _read_text(reader)}"
            )
        if 1 in offered:
            writer.write(b"\x01")
        elif 2 in offered:
            if password is None:
                raise PermissionError("the VNC server requires a password")
            writer.write(b"\x02")
            key = password.encode("latin-1")[:8].ljust(8, b"\x00")
            key = bytes(int(f"{byte:08b}"[::-1], 2) for byte in key)
            encryptor = Cipher(TripleDES(key * 3), modes.ECB()).encryptor()  # noqa: S305
            writer.write(encryptor.update(await reader.readexactly(16)) + encryptor.finalize())
        else:
            raise ConnectionError(
                f"the VNC server offers security types {sorted(offered)}; hud supports "
                "None (1) and VNC password (2)"
            )
        (result,) = struct.unpack(">I", await reader.readexactly(4))
        if result != 0:
            raise PermissionError(f"VNC authentication failed: {await _read_text(reader)}")

        writer.write(b"\x01")
        width, height = struct.unpack(">HH", await reader.readexactly(4))
        await reader.readexactly(16)
        await _read_text(reader)
        set_pixel_format = 0
        bits_per_pixel, depth, big_endian, true_colour = 32, 24, 0, 1
        red_max, green_max, blue_max = 255, 255, 255
        red_shift, green_shift, blue_shift = 0, 8, 16
        writer.write(
            struct.pack(
                ">B3xBBBBHHHBBB3x",
                set_pixel_format,
                bits_per_pixel,
                depth,
                big_endian,
                true_colour,
                red_max,
                green_max,
                blue_max,
                red_shift,
                green_shift,
                blue_shift,
            )
        )
        set_encodings, zlib_encoding = 2, 6
        writer.write(struct.pack(">BxHi", set_encodings, 1, zlib_encoding))
        await writer.drain()
    except BaseException:
        writer.close()
        raise
    return _Session(reader, writer, width, height, zlib.decompressobj().decompress)


class RFB(Capability):
    """A VNC/RFB server."""

    protocol: Literal["rfb"] = "rfb"
    password: str | None = None

    def open(self) -> AbstractAsyncContextManager[RFBClient]:
        """A connection to the screen, closed on exit."""
        return opened(partial(RFBClient.connect, self))


class RFBClient:
    """A live connection to an ``RFB`` capability."""

    def __init__(self, capability: RFB, session: _Session) -> None:
        self.capability = capability
        self._session = session
        self._x = 0
        self._y = 0
        self._buttons = 0

    @classmethod
    async def connect(cls, cap: RFB) -> Self:
        client = cls(cap, await _open(cap))
        try:
            await client._capture()
        except BaseException:
            await client.close()
            raise
        return client

    async def _reconnect(self) -> None:
        LOGGER.info("RFB stream desynced; reconnecting to %s", self.capability.url)
        await self.close()
        self._session = await _open(self.capability)
        await self._capture()

    @property
    def width(self) -> int:
        return self._session.width

    @property
    def height(self) -> int:
        return self._session.height

    @property
    def cursor(self) -> tuple[int, int]:
        """Where the pointer was last moved, in screen pixels."""
        return self._x, self._y

    async def _capture(self) -> Image.Image:
        session = self._session
        size = (session.width, session.height)
        session.writer.write(struct.pack(">BBHHHH", 3, 0, 0, 0, *size))
        frame = Image.new("RGB", size)
        covered = Image.new("L", size)
        while covered.getextrema() != (255, 255):
            await self._read_message(frame, covered)
        return frame

    async def _read_message(self, frame: Image.Image, covered: Image.Image) -> None:
        reader = self._session.reader
        framebuffer_update, bell, server_cut_text = 0, 2, 3
        raw_encoding, zlib_encoding = 0, 6
        (kind,) = await reader.readexactly(1)
        if kind == framebuffer_update:
            _, rectangles = struct.unpack(">BH", await reader.readexactly(3))
            for _ in range(rectangles):
                x, y, w, h, encoding = struct.unpack(">HHHHi", await reader.readexactly(12))
                if encoding == raw_encoding:
                    pixels = await reader.readexactly(w * h * 4)
                elif encoding == zlib_encoding:
                    (length,) = struct.unpack(">I", await reader.readexactly(4))
                    pixels = self._session.inflate(await reader.readexactly(length))
                else:
                    raise ConnectionError(f"the VNC server sent unrequested encoding {encoding}")
                frame.paste(Image.frombytes("RGB", (w, h), pixels, "raw", "RGBX"), (x, y))
                covered.paste(255, (x, y, x + w, y + h))
        elif kind == server_cut_text:
            await reader.readexactly(3)
            (length,) = struct.unpack(">I", await reader.readexactly(4))
            await reader.readexactly(length)
        elif kind != bell:
            raise ConnectionError(f"the VNC server sent unknown message type {kind}")

    async def screenshot(
        self,
        mime_type: Literal["image/png", "image/webp"] = "image/png",
        *,
        quality: int = 85,
        region: tuple[int, int, int, int] | None = None,
    ) -> tuple[bytes, Literal["image/png", "image/webp"]]:
        """The screen, or its ``region`` (left, top, right, bottom); reconnects on desync."""
        failures = 0
        while True:
            try:
                image = await self._capture()
                break
            except (ValueError, OSError, EOFError, zlib.error) as exc:
                failures += 1
                LOGGER.warning("screenshot failed (attempt %d): %s", failures, exc)
                if failures == 3:
                    raise
                await self._reconnect()
        if region is not None:
            image = image.crop(region)
        buffer = io.BytesIO()
        if mime_type == "image/webp":
            image.save(buffer, format="WEBP", quality=quality)
        else:
            image.save(buffer, format="PNG")
        return buffer.getvalue(), mime_type

    def _pointer(self) -> None:
        self._session.writer.write(struct.pack(">BBHH", 5, self._buttons, self._x, self._y))

    def move(self, x: int, y: int) -> None:
        """Move the pointer to ``(x, y)``, keeping any held buttons down."""
        self._x, self._y = x, y
        self._pointer()

    def button_down(self, button: int) -> None:
        self._buttons |= 1 << button
        self._pointer()

    def button_up(self, button: int) -> None:
        self._buttons &= ~(1 << button)
        self._pointer()

    @contextlib.contextmanager
    def holding_button(self, button: int) -> Generator[None]:
        self.button_down(button)
        try:
            yield
        finally:
            self.button_up(button)

    def click(self, button: int) -> None:
        with self.holding_button(button):
            pass

    def scroll(self, clicks: int, *, horizontal: bool = False) -> None:
        back, forward = (5, 6) if horizontal else (3, 4)
        for _ in range(abs(clicks)):
            self.click(forward if clicks > 0 else back)

    def _key(self, code: int, *, down: bool) -> None:
        self._session.writer.write(struct.pack(">BBxxI", 4, down, code))

    def key_down(self, key: str) -> None:
        """Press ``key`` (an X11 keysym name or a single character) and keep it down."""
        self._key(_KEYSYMS[key], down=True)

    def key_up(self, key: str) -> None:
        self._key(_KEYSYMS[key], down=False)

    @contextlib.contextmanager
    def holding_keys(self, *keys: str) -> Generator[None]:
        """Press ``keys`` in order for the block, then release them in reverse."""
        codes = [_KEYSYMS[key] for key in keys]
        for code in codes:
            self._key(code, down=True)
        try:
            yield
        finally:
            for code in reversed(codes):
                self._key(code, down=False)

    def press_keys(self, *keys: str) -> None:
        with self.holding_keys(*keys):
            pass

    def type_text(self, text: str) -> None:
        """Type ``text`` one character at a time; newlines press Return and tabs Tab."""
        codes = [_KEYSYMS[char] for char in text.replace("\r\n", "\n")]
        for code in codes:
            self._key(code, down=True)
            self._key(code, down=False)

    async def drain(self) -> None:
        """Flush queued pointer and keyboard events to the server."""
        await self._session.writer.drain()

    async def close(self) -> None:
        writer = self._session.writer
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()
