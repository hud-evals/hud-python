"""The computer-use MCP server, bridged into a CLI agent's workspace over SSH."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import secrets
import shlex
import sys
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, final

import asyncssh
import fastmcp
import mcp.types as mcp_types
from pydantic import Field, TypeAdapter

from hud.agents.cli import WINDOWS_SHELLS
from hud.agents.computer.claude import ACTIONS, ClaudeComputer
from hud.agents.computer.screen import Screen
from hud.capabilities.base import Capability
from hud.capabilities.rfb import RFBClient, ScreenshotEncoding
from hud.settings import HudSettings
from hud.utils.process import inherit_environment

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities.ssh import SSHClient

RFB_CAPABILITY_ENV = "HUD_RFB_CAPABILITY"
SCREENSHOT_ENCODING_ENV = "HUD_SCREENSHOT_ENCODING"
_PROCESS_CLOSE_TIMEOUT_S = 5.0
_BRIDGE_READY_TIMEOUT_S = 5.0
_REMOTE_TMP = PurePosixPath("/") / "tmp"

logger = logging.getLogger(__name__)


def create_computer_mcp(rfb: RFBClient, screenshot_encoding: ScreenshotEncoding) -> fastmcp.FastMCP:
    """Build a FastMCP server with one ``computer`` tool backed by ``rfb``."""

    mcp = fastmcp.FastMCP("computer-use")
    computer_actions = ClaudeComputer(Screen(rfb, screenshot_encoding))

    @mcp.tool()
    async def computer(
        action: Annotated[str, Field(json_schema_extra={"enum": list(ACTIONS)})],
        coordinate: list[int] | None = None,
        text: str | None = None,
        scroll_direction: str | None = None,
        scroll_amount: int | None = None,
        start_coordinate: list[int] | None = None,
        duration: float | None = None,
        repeat: int | None = None,
        region: list[int] | None = None,
    ) -> mcp_types.CallToolResult:
        """Control a remote screen — screenshot, click, type, key, scroll, move, drag, wait, zoom.

        Returns the resulting screenshot image so you can see the screen state.
        """
        arguments = {
            name: value
            for name, value in {
                "action": action,
                "coordinate": coordinate,
                "text": text,
                "scroll_direction": scroll_direction,
                "scroll_amount": scroll_amount,
                "start_coordinate": start_coordinate,
                "duration": duration,
                "repeat": repeat,
                "region": region,
            }.items()
            if value is not None
        }
        result = await computer_actions.run(arguments)
        return mcp_types.CallToolResult.model_validate(
            result.model_dump(mode="json", by_alias=True, exclude_none=True, exclude={"call_id"})
        )

    return mcp


@final
class _BridgeSettings(HudSettings):
    """What ``bridge_computer_mcp`` hands its child process. The environment, not argv,
    carries it: a capability's params can hold credentials, and argv is visible to every
    user of the host."""

    capability: str = Field(validation_alias=RFB_CAPABILITY_ENV)
    screenshot_encoding: str = Field(validation_alias=SCREENSHOT_ENCODING_ENV)


async def run_computer_mcp() -> None:
    """Run computer-use over stdio in a controller-side child process."""
    bridge = _BridgeSettings()
    capability = Capability(**json.loads(bridge.capability))
    screenshot_encoding = TypeAdapter(ScreenshotEncoding).validate_json(bridge.screenshot_encoding)

    rfb = await RFBClient.connect(capability)
    try:
        await create_computer_mcp(rfb, screenshot_encoding).run_async(
            transport="stdio",
            show_banner=False,
        )
    finally:
        await rfb.close()


@asynccontextmanager
async def bridge_computer_mcp(
    ssh: SSHClient,
    capability: Capability,
    screenshot_encoding: ScreenshotEncoding,
    *,
    shell: str,
) -> AsyncGenerator[dict[str, Any]]:
    """Bridge a controller-side computer MCP process into a remote POSIX shell."""
    if shell in WINDOWS_SHELLS:
        raise RuntimeError(f"computer use needs a POSIX workspace, not a {shell} shell")

    token = secrets.token_hex(16)
    request = shlex.quote(str(_REMOTE_TMP / f"hud-computer-{token}.request"))
    response = shlex.quote(str(_REMOTE_TMP / f"hud-computer-{token}.response"))
    cleanup = shlex.quote(f"rm -f -- {request} {response}")
    bridge = await ssh.create_process(
        "set -eu; umask 077; "
        f"rm -f -- {request} {response}; mkfifo -- {request} {response}; "
        f"trap {cleanup} EXIT HUP INT TERM; "
        "printf 'ready\\n' >&2; "
        f"cat {request} & reader=$!; cat > {response}; wait $reader"
    )
    local: asyncio.subprocess.Process | None = None
    tasks: list[asyncio.Task[None]] = []
    try:
        ready = await asyncio.wait_for(bridge.stderr.readline(), _BRIDGE_READY_TIMEOUT_S)
        if ready != b"ready\n":
            detail = ready.decode("utf-8", "replace").strip()
            raise RuntimeError(detail or "computer MCP SSH bridge did not become ready")

        environ = inherit_environment(
            {
                # The routed capability whole: the child dials its local address.
                RFB_CAPABILITY_ENV: json.dumps(dataclasses.asdict(capability)),
                SCREENSHOT_ENCODING_ENV: screenshot_encoding.model_dump_json(),
            }
        )
        local = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "hud.agents.computer.mcp",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=environ,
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
            await asyncio.wait_for(bridge.wait_closed(), _PROCESS_CLOSE_TIMEOUT_S)
        if local is not None:
            assert local.stdin is not None
            local.stdin.close()
            if local.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    local.terminate()
            try:
                await asyncio.wait_for(local.wait(), _PROCESS_CLOSE_TIMEOUT_S)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    local.kill()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(local.wait(), _PROCESS_CLOSE_TIMEOUT_S)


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
    asyncio.run(run_computer_mcp())
