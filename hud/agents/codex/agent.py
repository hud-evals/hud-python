from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, override

from mcp.types import CallToolResult

from hud.agents.cli import MCP_SERVER_NAME, CLIAgent, CLILaunch, ModelEndpoint
from hud.agents.types import AgentStep, CodexCLIConfig, ToolStep
from hud.capabilities.mcp import tool_result
from hud.telemetry.context import get_trace_headers
from hud.types.content import TextContent, ToolCall, ToolResult

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from pydantic import AwareDatetime, JsonValue

    from hud.capabilities import MCP, RFB, SSHClient
    from hud.types.agent import Run

logger = logging.getLogger(__name__)


def _toml(value: JsonValue | dict[str, str]) -> str:
    match value:
        case dict():
            pairs = (f"{json.dumps(k, ensure_ascii=False)}={_toml(v)}" for k, v in value.items())
            return "{" + ",".join(pairs) + "}"
        case list():
            return "[" + ",".join(_toml(item) for item in value) + "]"
        case None:
            raise ValueError("a Codex setting cannot be null: leave it out of cli_settings")
        case _:
            return json.dumps(value, ensure_ascii=False, allow_nan=False)


class CodexEvents:
    def __init__(self, run: Run, *, model: str, started_at: AwareDatetime) -> None:
        self.run = run
        self.model = model
        self.agent_started_at = started_at
        self.item_started_at: dict[str, AwareDatetime] = {}
        self.saw_completion = False
        self.error: str | None = None

    def consume(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        event = json.loads(line)
        received_at = datetime.now(UTC)
        match event.get("type"):
            case "thread.started":
                self.run.trace.extra["codex_thread_id"] = event["thread_id"]
            case "turn.started":
                self.agent_started_at = received_at
            case "item.started":
                item = event["item"]
                self.item_started_at[item["id"]] = received_at
            case "item.completed":
                self.record(event["item"], received_at)
            case "turn.completed":
                self.run.trace.extra["usage"] = event["usage"]
                self.saw_completion = True
            case "turn.failed":
                self.error = event["error"]["message"]
            case "error":
                self.error = event["message"]

    def finish(self, returncode: int, stderr: str) -> None:
        if returncode == 0 and self.saw_completion:
            return

        error = None if self.saw_completion else self.error
        if returncode != 0:
            self.run.trace.extra["returncode"] = returncode
            fallback = stderr.strip() or f"codex CLI exited with return code {returncode}"
        else:
            fallback = "codex CLI exited without a turn.completed event"
        if stderr and error is None:
            self.run.trace.extra["stderr"] = stderr
        raise RuntimeError(error or fallback)

    def record(self, item: dict[str, Any], received_at: AwareDatetime) -> None:
        item_id = item["id"]
        started_at = self.item_started_at.pop(item_id, self.agent_started_at)
        match item["type"]:
            case "agent_message":
                text = item["text"]
                self.run.trace.content = text
                self.run.record(
                    AgentStep(
                        content=text,
                        model=self.model,
                        raw=item,
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
            case "reasoning":
                self.run.record(
                    AgentStep(
                        reasoning=item["text"],
                        model=self.model,
                        raw=item,
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
            case "command_execution" | "file_change" | "mcp_tool_call" | "web_search":
                self.record_tool(item, started_at, received_at)
            case _:
                self.run.record(
                    AgentStep(
                        raw=item,
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
        self.agent_started_at = received_at

    def record_tool(
        self, item: dict[str, Any], started_at: AwareDatetime, ended_at: AwareDatetime
    ) -> None:
        call_id = item["id"]
        match item["type"]:
            case "command_execution":
                call = ToolCall(
                    id=call_id,
                    name="shell",
                    arguments={"command": item["command"]},
                )
                result = ToolResult(
                    content=[TextContent(text=item["aggregated_output"])],
                    is_error=item["status"] != "completed" or item["exit_code"] not in (None, 0),
                )
            case "file_change":
                changes = item["changes"]
                call = ToolCall(
                    id=call_id,
                    name="apply_patch",
                    arguments={"changes": changes},
                )
                result = ToolResult(
                    content=[
                        TextContent(
                            text="\n".join(
                                f"{change['kind']}: {change['path']}" for change in changes
                            ),
                        )
                    ],
                    is_error=item["status"] != "completed",
                )
            case "mcp_tool_call":
                call = ToolCall(
                    id=call_id,
                    name=item["tool"],
                    arguments=item["arguments"],
                )
                raw_result = item.get("result") or {}
                error = item.get("error")
                result = tool_result(
                    CallToolResult.model_validate(
                        {
                            "content": raw_result.get("content")
                            or ([{"type": "text", "text": error["message"]}] if error else []),
                            "structuredContent": raw_result.get("structured_content"),
                            "isError": item["status"] == "failed",
                        }
                    )
                )
            case "web_search":
                call = ToolCall(
                    id=call_id,
                    name="web_search",
                    arguments={"query": item["query"], "action": item["action"]},
                )
                result = ToolResult(
                    content=[
                        TextContent(
                            text=json.dumps(item["action"], separators=(",", ":")),
                        )
                    ],
                    is_error=False,
                )
            case _:
                raise ValueError(f"unsupported Codex tool item {item['type']!r}")

        self.run.record(
            ToolStep(
                call=call,
                result=result,
                raw=item,
                started_at=started_at,
                ended_at=ended_at,
            )
        )


class CodexCLIAgent(CLIAgent[CodexCLIConfig]):
    name = "codex_cli"
    provider = "openai"
    executable = "codex"
    managed_paths: ClassVar[dict[str, str]] = {
        "linux-x64": "/usr/local/lib/agents/codex/bin/codex",
        "linux-x64-musl": "/usr/local/lib/agents/codex/bin/codex",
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
        connection = endpoint.connection if endpoint is not None else None
        env: dict[str, str] = {}
        own: dict[str, str | dict[str, str]] = {
            "model": self.config.model,
            "sandbox_mode": "danger-full-access" if connection is not None else self.config.sandbox,
            "approval_policy": "never",
        }
        if self.config.reasoning_effort is not None:
            own["model_reasoning_effort"] = self.config.reasoning_effort
        if system := self.config.system_prompt:
            if system.replace:
                own["model_instructions_file"] = f"{run_dir}/system.md"
                await ssh.write_text(f"{run_dir}/system.md", system.text)
            else:
                own["developer_instructions"] = system.text
        for index, capability in enumerate(tools):
            if capability.transport != "streamable-http":
                raise ValueError(
                    f"MCP server {capability.name!r} uses transport "
                    f"{capability.transport!r}; "
                    "codex exec reaches only streamable-HTTP MCP servers"
                )
            if not MCP_SERVER_NAME.fullmatch(capability.name):
                raise ValueError(
                    f"MCP server name {capability.name!r} cannot be a codex config key; "
                    "use letters, digits, '_' and '-'"
                )
            server = f"mcp_servers.{capability.name}"
            own[f"{server}.url"] = str(capability.env_url)
            own[f"{server}.default_tools_approval_mode"] = "approve"
            if trace_headers := get_trace_headers():
                own[f"{server}.http_headers"] = trace_headers
            if capability.auth_token:
                env[f"MCP_TOKEN_{index}"] = capability.auth_token
                own[f"{server}.bearer_token_env_var"] = f"MCP_TOKEN_{index}"

        if endpoint is not None:
            env["CODEX_HOME"] = run_dir
            env["INFERENCE_API_KEY"] = endpoint.key
            own |= {
                "model_provider": "inference",
                "model_providers.inference.name": "Inference",
                "model_providers.inference.base_url": endpoint.url,
                "model_providers.inference.env_key": "INFERENCE_API_KEY",
                "model_providers.inference.wire_api": "responses",
            }
            if endpoint.headers:
                own["model_providers.inference.http_headers"] = endpoint.headers

        args = [
            executable,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
        ]
        for name, value in (*self.config.cli_settings.items(), *own.items()):
            args.extend(["-c", f"{name}={_toml(value)}"])
        args.append("-")
        events = CodexEvents(run, model=self.config.model, started_at=datetime.now(UTC))
        yield CLILaunch(args, env, own, prompt, events.consume, events.finish)
