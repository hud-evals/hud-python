from __future__ import annotations

import json
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, override

from hud.agents.cli import CLIAgent, CLILaunch, ModelEndpoint
from hud.agents.computer import bridge_computer_mcp
from hud.agents.types import ClaudeCLIConfig
from hud.telemetry.context import get_trace_headers

from .events import ClaudeEvents

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities import MCP, RFB, SSHClient
    from hud.types.agent import Run


_MCP_SERVER_TYPES = {"streamable-http": "http", "sse": "sse"}


class ClaudeCLIAgent(CLIAgent[ClaudeCLIConfig]):
    name = "claude_cli"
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
        run_dir: str,
        prompt: str,
        tools: list[MCP],
        screens: list[RFB],
    ) -> AsyncGenerator[CLILaunch]:
        mcp_config_path = f"{run_dir}/mcp.json"
        async with AsyncExitStack() as resources:
            mcp_servers: dict[str, dict[str, Any]] = {}
            for tool in tools:
                headers = get_trace_headers()
                if tool.auth_token:
                    headers["Authorization"] = f"Bearer {tool.auth_token}"
                mcp_servers[tool.name] = {
                    "type": _MCP_SERVER_TYPES[tool.transport],
                    "url": str(tool.env_url),
                    "headers": headers,
                }
            for screen in screens:
                name = "computer-use" if len(screens) == 1 else f"computer-use-{screen.name}"
                mcp_servers[name] = await resources.enter_async_context(
                    bridge_computer_mcp(ssh, screen, self.config.screenshot_encoding)
                )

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
                env["CLAUDE_CONFIG_DIR"] = run_dir

            args = [
                executable,
                "--verbose",
                "--input-format=stream-json",
                "--output-format=stream-json",
                "--include-partial-messages",
                "--print",
                "--thinking-display=summarized",
                f"--permission-mode={self.config.permission_mode}",
            ]
            own = ["model", "permissions.defaultMode", *(f"env.{name}" for name in env)]
            if self.config.reasoning_effort is not None:
                args.extend(["--effort", self.config.reasoning_effort])
                own.extend(["effortLevel", "env.CLAUDE_CODE_EFFORT_LEVEL"])
            if self.config.cli_settings:
                settings_path = f"{run_dir}/cli-settings.json"
                settings = json.dumps(self.config.cli_settings, allow_nan=False)
                await ssh.write_text(settings_path, settings)
                args.extend(["--settings", settings_path])
            if system := self.config.system_prompt:
                flag = "--system-prompt" if system.replace else "--append-system-prompt"
                args.extend([flag, system.text])
            for allowed in self.config.allowed_tools:
                args.extend(["--allowedTools", allowed])
            for disallowed in self.config.disallowed_tools:
                args.extend(["--disallowedTools", disallowed])
            if mcp_servers:
                args.extend(["--mcp-config", mcp_config_path])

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
            if mcp_servers:
                await ssh.write_text(
                    mcp_config_path, json.dumps({"mcpServers": mcp_servers}, indent=2)
                )
            events = ClaudeEvents(run, started_at=datetime.now(UTC))
            try:
                yield CLILaunch(args, env, own, input_text, events.consume, events.finish)
            finally:
                events.end_response()
