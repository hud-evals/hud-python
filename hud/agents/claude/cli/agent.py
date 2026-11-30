"""ClaudeCLIAgent — runs ``claude`` CLI over SSH inside the env workspace."""

from __future__ import annotations

import json
import logging
import shlex
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import asyncssh
from typing_extensions import override

from hud.agents.cli import (
    WINDOWS_SHELLS,
    CLIAgent,
    CLILaunch,
    ModelEndpoint,
    powershell,
    powershell_quote,
)
from hud.agents.computer import mcp as computer_mcp
from hud.agents.types import ClaudeCLIConfig
from hud.telemetry.context import get_trace_headers
from hud.utils.time import now_iso

from .events import ClaudeEvents

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities import Capability, MCPClient, RFBClient, SSHClient
    from hud.eval.run import Run

logger = logging.getLogger(__name__)

INPUT_PATH = ".hud_input.jsonl"
MCP_CONFIG_PATH = ".hud_mcp_config.json"
RUN_SCRIPT_PATH = ".hud_run.bat"

_MCP_SERVER_TYPES = {"streamable-http": "http", "sse": "sse", "websocket": "ws"}


class ClaudeCLIAgent(CLIAgent[ClaudeCLIConfig]):
    """Runs the ``claude`` CLI in the environment's workspace over SSH.

    The run's MCP capabilities become its MCP servers; RFB computers are bridged in over SSH.
    """

    config_cls = ClaudeCLIConfig
    provider = "anthropic"
    executable = "claude"
    managed_paths: ClassVar[dict[str, str]] = {
        "linux-x64": "/usr/local/lib/agents/claude/linux-x64/claude",
        "linux-x64-musl": "/usr/local/lib/agents/claude/linux-x64-musl/claude",
    }

    @override
    @asynccontextmanager
    async def launch(
        self,
        run: Run,
        *,
        ssh: SSHClient,
        executable: str,
        endpoint: ModelEndpoint | None,
        prompt: str,
        tools: list[Capability[MCPClient]],
        screens: list[Capability[RFBClient]],
    ) -> AsyncGenerator[CLILaunch]:
        shell = ssh.capability.params.get("shell", "bash")
        windows = shell in WINDOWS_SHELLS
        connection = endpoint.connection if endpoint is not None else None
        async with AsyncExitStack() as resources:
            mcp_servers: dict[str, dict[str, Any]] = {}
            for capability in (*tools, *screens):
                if capability.protocol == "mcp":
                    name = capability.name
                    headers = get_trace_headers()
                    if token := capability.params.get("auth_token"):
                        headers["Authorization"] = f"Bearer {token}"
                    server: dict[str, Any] = {
                        "type": _MCP_SERVER_TYPES[capability.params["transport"]],
                        # The CLI runs inside the environment, where the server lives.
                        "url": capability.env_url,
                        "headers": headers,
                    }
                else:
                    name = (
                        "computer-use" if len(screens) == 1 else f"computer-use-{capability.name}"
                    )
                    server = await resources.enter_async_context(
                        computer_mcp.bridge_computer_mcp(
                            ssh,
                            capability,
                            self.config.screenshot_encoding,
                            shell=shell,
                        )
                    )
                mcp_servers[name] = server

            env: dict[str, str] = {
                "ANTHROPIC_MODEL": self.config.model,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_AUTOUPDATER": "1",
                "IS_SANDBOX": "1",
            }
            if endpoint is not None:
                env["ANTHROPIC_BASE_URL"] = endpoint.url
                env["ANTHROPIC_API_KEY"] = endpoint.key
                if endpoint.headers:
                    env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(
                        f"{name}: {value}" for name, value in endpoint.headers.items()
                    )
                if endpoint.gateway:
                    env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
            # PowerShell's environment ignores case.
            taken = {key.casefold() for key in env}
            if endpoint is not None:
                taken.add("claude_config_dir")
            if clash := sorted(key for key in self.config.env if key.casefold() in taken):
                raise ValueError(f"the agent sets {', '.join(clash)} itself")
            env.update(self.config.env)

            args = [
                "--verbose",
                "--input-format=stream-json",
                "--output-format=stream-json",
                "--print",
                "--thinking-display=summarized",
                f"--permission-mode={self.config.permission_mode}",
            ]
            if self.config.reasoning_effort is not None:
                args.extend(["--effort", self.config.reasoning_effort])
            if self.config.system_prompt:
                args.extend(["--system-prompt", self.config.system_prompt])
            for tool in self.config.allowed_tools:
                args.extend(["--allowedTools", tool])
            for tool in self.config.disallowed_tools:
                args.extend(["--disallowedTools", tool])
            if mcp_servers:
                args.extend(["--mcp-config", MCP_CONFIG_PATH])

            # Injected credentials get a throwaway CLAUDE_CONFIG_DIR, so the host user's login,
            # settings, memory and MCP servers stay out of the run; otherwise they apply.
            if windows:
                invocation = (
                    f"Get-Content -Raw -Encoding UTF8 {powershell_quote(INPUT_PATH)}"
                    f" | & {powershell_quote(executable)} "
                    f"{' '.join(powershell_quote(arg) for arg in args)}"
                )
                statements = [
                    *(f"$env:{key}={powershell_quote(value)}" for key, value in env.items()),
                    f"{invocation}; $hudExitCode=$LASTEXITCODE",
                ]
                if endpoint is not None:
                    statements = [
                        "$claudeConfig=Join-Path ([System.IO.Path]::GetTempPath()) "
                        "('hud-claude-' + [System.Guid]::NewGuid())",
                        "New-Item -ItemType Directory -Force -Path $claudeConfig | Out-Null",
                        "$env:CLAUDE_CONFIG_DIR=$claudeConfig",
                        *statements[:-1],
                        f"try {{ {statements[-1]} }} "
                        "finally { Remove-Item -Recurse -Force $claudeConfig }",
                    ]
                command = powershell(";".join([*statements, "exit $hudExitCode"]))
            else:
                env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
                cli = " ".join(shlex.quote(arg) for arg in [executable, *args])
                statements: list[str] = []
                if endpoint is not None:
                    statements.append(
                        'claude_config=$(mktemp -d "${TMPDIR:-/tmp}/hud-claude.XXXXXX") || exit 1'
                    )
                    # Under exec no trap survives; the sandbox holding a guarded connection is
                    # discarded after the rollout.
                    if connection is None:
                        statements.append("trap 'rm -rf -- \"$claude_config\"' EXIT")
                    statements.append('export CLAUDE_CONFIG_DIR="$claude_config"')
                statements.append('export PATH="$HOME/.local/bin:$PATH"')
                # A guarded connection is bound to the launched process, so exec the CLI itself.
                exec_ = "exec env " if connection is not None else ""
                statements.append(f"{exec_}{env_prefix} {cli}")
                command = "; ".join(statements)

            input_text = (
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt}],
                        },
                    }
                )
                + "\n"
            )
            files: list[str] = []
            try:
                if mcp_servers:
                    await ssh.write_text(
                        MCP_CONFIG_PATH, json.dumps({"mcpServers": mcp_servers}, indent=2)
                    )
                    files.append(MCP_CONFIG_PATH)
                if windows:
                    await ssh.write_text(INPUT_PATH, input_text)
                    await ssh.write_text(RUN_SCRIPT_PATH, f"@echo off\r\n{command}\r\n")
                    files += [INPUT_PATH, RUN_SCRIPT_PATH]
                    command = f"cmd /c {RUN_SCRIPT_PATH}"

                events = ClaudeEvents(run, started_at=now_iso())
                yield CLILaunch(
                    command, None if windows else input_text, events.consume, events.finish
                )
            finally:
                if files:
                    if windows:
                        cleanup = f"cmd /c del /f /q {' '.join(files)} 2>nul"
                    else:
                        cleanup = "rm -f -- " + " ".join(shlex.quote(path) for path in files)
                    try:
                        await ssh.run(cleanup, check=False)
                    except (OSError, asyncssh.Error):
                        logger.warning("Failed to remove Claude CLI runtime files")
