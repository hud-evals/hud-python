from __future__ import annotations

import json
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from hud.agents.cli import CLIAgent, CLILaunch, ModelEndpoint, cli_command
from hud.agents.computer import bridge_computer_mcp
from hud.agents.types import ClaudeCLIConfig
from hud.telemetry.context import get_trace_headers

from .events import ClaudeEvents

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities import MCPClient, RFBClient, SSHClient
    from hud.types.capability import Capability
    from hud.types.trace import Run


_MCP_SERVER_TYPES = {"streamable-http": "http", "sse": "sse", "websocket": "ws"}


class ClaudeCLIAgent(CLIAgent[ClaudeCLIConfig]):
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
        run_dir: str,
        prompt: str,
        tools: list[Capability[MCPClient]],
        screens: list[Capability[RFBClient]],
    ) -> AsyncGenerator[CLILaunch]:
        separator = "\\" if ssh.is_windows else "/"
        mcp_config_path, input_path = (
            f"{run_dir}{separator}{name}" for name in ("mcp.json", "input.jsonl")
        )
        async with AsyncExitStack() as resources:
            mcp_servers: dict[str, dict[str, Any]] = {}
            for tool in tools:
                headers = get_trace_headers()
                if token := tool.params.get("auth_token"):
                    headers["Authorization"] = f"Bearer {token}"
                mcp_servers[tool.name] = {
                    "type": _MCP_SERVER_TYPES[tool.params["transport"]],
                    "url": tool.env_url,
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
            taken = {key.casefold() for key in env}
            if clash := sorted(key for key in self.config.env if key.casefold() in taken):
                raise ValueError(f"the agent sets {', '.join(clash)} itself")
            env.update(self.config.env)

            args = [
                executable,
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
            await ssh.write_text(input_path, input_text)
            command = cli_command(ssh, args, env, stdin_path=input_path)
            events = ClaudeEvents(run, started_at=datetime.now(UTC))
            yield CLILaunch(command, None, events.consume, events.finish)
