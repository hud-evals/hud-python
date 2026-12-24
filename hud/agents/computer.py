from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import logging
import re
import shlex
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal, final

import asyncssh
import fastmcp
from fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import Field

from hud.agents.cli import PROCESS_CLOSE_TIMEOUT_S
from hud.capabilities.rfb import RFBClient, ScreenshotEncoding
from hud.settings import HudSettings
from hud.types.capability import Capability
from hud.utils.process import inherit_environment

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities.ssh import SSHClient

_BRIDGE_READY_TIMEOUT_S = 5.0

_KEYSYMS: dict[str, str] = {
    "alt": "Alt_L",
    "option": "Alt_L",
    "ctrl": "Control_L",
    "control": "Control_L",
    "shift": "Shift_L",
    "meta": "Super_L",
    "super": "Super_L",
    "win": "Super_L",
    "cmd": "Super_L",
    "command": "Super_L",
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "backspace": "BackSpace",
    "del": "Delete",
    "delete": "Delete",
    "home": "Home",
    "end": "End",
    "pageup": "Page_Up",
    "pagedown": "Page_Down",
    "arrowup": "Up",
    "arrowdown": "Down",
    "arrowleft": "Left",
    "arrowright": "Right",
    "capslock": "Caps_Lock",
    "printscreen": "Print",
}

logger = logging.getLogger(__name__)


def create_computer_mcp(rfb: RFBClient, encoding: ScreenshotEncoding) -> fastmcp.FastMCP:
    mcp = fastmcp.FastMCP("computer-use")

    @mcp.tool(
        description="Control a remote screen — screenshot, click, type, key, scroll, move, drag, "
        "wait, zoom.\n\nReturns the resulting screenshot image so you can see the screen state."
    )
    async def computer(
        action: Literal[
            "screenshot",
            "zoom",
            "cursor_position",
            "left_click",
            "click",
            "right_click",
            "middle_click",
            "double_click",
            "triple_click",
            "mouse_move",
            "move",
            "left_mouse_down",
            "left_mouse_up",
            "type",
            "key",
            "hold_key",
            "scroll",
            "left_click_drag",
            "drag",
            "wait",
        ],
        coordinate: list[int] | None = None,
        text: str | None = None,
        scroll_direction: str | None = None,
        scroll_amount: int | None = None,
        start_coordinate: list[int] | None = None,
        duration: float | None = None,
        repeat: int | None = None,
        region: list[int] | None = None,
    ) -> CallToolResult:
        chords = [
            [_KEYSYMS.get(key.lower(), key) for key in chord.split("+") if key]
            for chord in re.sub(r"\s*\+\s*", "+", text or "").split()
            if chord.strip("+")
        ]
        held = [key for chord in chords for key in chord]
        crop = None

        def point(name: str, value: list[int] | None) -> tuple[int, int]:
            if value is None or len(value) != 2:
                raise ToolError(f"{action} needs {name} as [x, y], not {value}")
            return value[0], value[1]

        if action in ("hold_key", "wait") and duration is not None and duration < 0:
            raise ToolError(f"{action} needs a duration of 0 or more seconds, not {duration}")
        if action in ("key", "hold_key") and not chords:
            raise ToolError(f"{action} needs text naming the keys, such as 'ctrl+c'")

        match action:
            case "screenshot":
                pass
            case "zoom":
                if region is None or len(region) != 4:
                    raise ToolError(
                        f"zoom needs region as [left, top, right, bottom], not {region}"
                    )
                crop = (region[0], region[1], region[2], region[3])
            case "cursor_position":
                x, y = rfb.cursor
                return CallToolResult(content=[TextContent(type="text", text=f"({x}, {y})")])
            case (
                "left_click"
                | "click"
                | "right_click"
                | "middle_click"
                | "double_click"
                | "triple_click"
            ):
                if coordinate is not None:
                    rfb.move(*point("coordinate", coordinate))
                with rfb.holding_keys(*held):
                    for index in range({"double_click": 2, "triple_click": 3}.get(action, 1)):
                        if index:
                            await asyncio.sleep(0.1)
                        rfb.click({"middle_click": 1, "right_click": 2}.get(action, 0))
            case "mouse_move" | "move":
                rfb.move(*point("coordinate", coordinate))
            case "left_mouse_down":
                rfb.button_down(0)
            case "left_mouse_up":
                rfb.button_up(0)
            case "type":
                if not text:
                    raise ToolError("type needs text")
                rfb.type_text(text)
            case "key":
                repeat = 1 if repeat is None else repeat
                if not 1 <= repeat <= 100:
                    raise ToolError(f"key needs a repeat of 1 to 100, not {repeat}")
                for _ in range(repeat):
                    for chord in chords:
                        rfb.press_keys(*chord)
                        await rfb.drain()
            case "hold_key":
                with rfb.holding_keys(chords[0][0]):
                    await asyncio.sleep(duration or 0)
            case "scroll":
                if scroll_direction not in ("up", "down", "left", "right"):
                    raise ToolError(
                        "scroll needs a scroll_direction of up, down, left or right, "
                        f"not {scroll_direction!r}"
                    )
                if scroll_amount is None or scroll_amount < 0:
                    raise ToolError(
                        f"scroll needs a scroll_amount of 0 or more, not {scroll_amount}"
                    )
                if coordinate is not None:
                    rfb.move(*point("coordinate", coordinate))
                with rfb.holding_keys(*held):
                    rfb.scroll(
                        scroll_amount if scroll_direction in ("down", "right") else -scroll_amount,
                        horizontal=scroll_direction in ("left", "right"),
                    )
            case "left_click_drag" | "drag":
                x, y = point("start_coordinate", start_coordinate)
                to_x, to_y = point("coordinate", coordinate)
                with rfb.holding_keys(*held):
                    rfb.move(x, y)
                    await rfb.drain()
                    await asyncio.sleep(0.2)
                    with rfb.holding_button(0):
                        await rfb.drain()
                        await asyncio.sleep(0.2)
                        steps = max(1, min(24, max(abs(to_x - x), abs(to_y - y)) // 16))
                        for step in range(1, steps + 1):
                            rfb.move(x + (to_x - x) * step // steps, y + (to_y - y) * step // steps)
                            await rfb.drain()
                            await asyncio.sleep(0.025)
                        await asyncio.sleep(0.2)
            case "wait":
                await asyncio.sleep(duration or 0)

        await rfb.drain()
        data, mime_type = await rfb.screenshot(
            encoding.mime_type, quality=encoding.quality, region=crop
        )
        image = base64.b64encode(data).decode("ascii")
        return CallToolResult(content=[ImageContent(type="image", data=image, mime_type=mime_type)])

    return mcp


@final
class _BridgeSettings(HudSettings):
    capability: Capability = Field(validation_alias="HUD_RFB_CAPABILITY")
    encoding: ScreenshotEncoding = Field(validation_alias="HUD_SCREENSHOT_ENCODING")


async def _serve_bridge() -> None:
    bridge = _BridgeSettings()
    rfb = await RFBClient.connect(bridge.capability)
    try:
        await create_computer_mcp(rfb, bridge.encoding).run_async(
            transport="stdio", show_banner=False
        )
    finally:
        await rfb.close()


@asynccontextmanager
async def bridge_computer_mcp(
    ssh: SSHClient, screen: Capability[RFBClient], encoding: ScreenshotEncoding
) -> AsyncGenerator[dict[str, Any]]:
    """An MCP server config through which a CLI in the box drives ``screen`` from here."""
    if ssh.is_windows:
        raise RuntimeError("computer use needs a POSIX workspace, not a Windows shell")

    bridge = await ssh.create_process(
        "set -eu; umask 077; dir=$(mktemp -d); "
        """trap 'rm -rf -- "$dir"' EXIT HUP INT TERM; """
        'mkfifo -- "$dir/request" "$dir/response"; '
        """printf '%s\\n' "$dir" >&2; """
        'cat "$dir/request" & reader=$!; cat > "$dir/response"; wait $reader'
    )
    local: asyncio.subprocess.Process | None = None
    tasks: list[asyncio.Task[None]] = []
    try:
        ready = await asyncio.wait_for(bridge.stderr.readline(), _BRIDGE_READY_TIMEOUT_S)
        directory = ready.decode("utf-8", "replace").strip()
        if not directory.startswith("/"):
            raise RuntimeError(directory or "computer MCP SSH bridge did not become ready")
        request = shlex.quote(f"{directory}/request")
        response = shlex.quote(f"{directory}/response")

        local = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "hud.agents.computer",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=inherit_environment(
                {
                    "HUD_RFB_CAPABILITY": json.dumps(dataclasses.asdict(screen)),
                    "HUD_SCREENSHOT_ENCODING": encoding.model_dump_json(),
                }
            ),
        )
        assert local.stdin is not None
        assert local.stdout is not None
        assert local.stderr is not None
        tasks = [
            asyncio.create_task(_copy_stream(bridge.stdout, local.stdin)),
            asyncio.create_task(_copy_stream(local.stdout, bridge.stdin)),
            asyncio.create_task(_log_stream(bridge.stderr, "SSH bridge")),
            asyncio.create_task(_log_stream(local.stderr, "computer MCP")),
        ]
        relay = f"cat {response} & reader=$!; cat > {request}; wait $reader"
        yield {"type": "stdio", "command": "sh", "args": ["-c", relay]}
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        bridge.stdin.close()
        bridge.channel.close()
        with contextlib.suppress(OSError, TimeoutError, asyncssh.Error):
            await asyncio.wait_for(bridge.wait_closed(), PROCESS_CLOSE_TIMEOUT_S)
        if local is not None:
            assert local.stdin is not None
            local.stdin.close()
            if local.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    local.terminate()
            try:
                await asyncio.wait_for(local.wait(), PROCESS_CLOSE_TIMEOUT_S)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    local.kill()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(local.wait(), PROCESS_CLOSE_TIMEOUT_S)


async def _copy_stream(
    reader: asyncio.StreamReader | asyncssh.SSHReader[bytes],
    writer: asyncio.StreamWriter | asyncssh.SSHWriter[bytes],
) -> None:
    try:
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    finally:
        writer.close()


async def _log_stream(
    reader: asyncio.StreamReader | asyncssh.SSHReader[bytes],
    source: str,
) -> None:
    while line := await reader.readline():
        logger.warning("%s: %s", source, line.decode("utf-8", "replace").rstrip())


if __name__ == "__main__":
    asyncio.run(_serve_bridge())
