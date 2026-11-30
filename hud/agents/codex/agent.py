"""Codex CLI harness over a workspace SSH capability."""

from __future__ import annotations

import json
import logging
import re
import shlex
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from hud.agents.cli import (
    WINDOWS_SHELLS,
    CLIAgent,
    CLILaunch,
    ModelEndpoint,
    powershell,
    powershell_quote,
)
from hud.agents.types import AgentStep, CodexCLIConfig, ToolStep
from hud.telemetry.context import get_trace_headers
from hud.types import Step, TextContent, ToolCall, ToolResult
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities import Capability, MCPClient, RFBClient, SSHClient
    from hud.eval.run import Run

logger = logging.getLogger(__name__)

_CODEX_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _toml_table(values: dict[str, str]) -> str:
    """``values`` as a TOML inline table, the form ``-c`` takes for a header map."""
    return "{" + ",".join(f"{json.dumps(k)}={json.dumps(v)}" for k, v in values.items()) + "}"


class CodexEvents:
    """Translate ``codex exec --json`` events into canonical HUD steps."""

    def __init__(self, run: Run, *, model: str, started_at: str) -> None:
        self.run = run
        self.model = model
        self.agent_started_at = started_at
        self.item_started_at: dict[str, str] = {}
        self.saw_completion = False
        self.error: str | None = None

    def consume(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        event = json.loads(line)
        received_at = now_iso()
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
        trace = self.run.trace
        error = self.error
        if returncode != 0:
            trace.extra["returncode"] = returncode
            error = error or stderr.strip() or f"codex CLI exited with return code {returncode}"
        elif error is None and not self.saw_completion:
            error = "codex CLI exited without a turn.completed event"

        if error is not None and stderr and self.error is None:
            trace.extra["stderr"] = stderr
        if error is not None:
            raise RuntimeError(error)

    def record(self, item: dict[str, Any], received_at: str) -> None:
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
                    Step(
                        source="agent",
                        extra={"codex_item": item},
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
        self.agent_started_at = received_at

    def record_tool(self, item: dict[str, Any], started_at: str, ended_at: str) -> None:
        call_id = item["id"]
        match item["type"]:
            case "command_execution":
                call = ToolCall(
                    id=call_id,
                    name="shell",
                    arguments={"command": item["command"]},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[TextContent(type="text", text=item["aggregated_output"])],
                    isError=item["status"] != "completed" or item["exit_code"] not in (None, 0),
                )
            case "file_change":
                changes = item["changes"]
                call = ToolCall(
                    id=call_id,
                    name="apply_patch",
                    arguments={"changes": changes},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[
                        TextContent(
                            type="text",
                            text="\n".join(
                                f"{change['kind']}: {change['path']}" for change in changes
                            ),
                        )
                    ],
                    isError=item["status"] != "completed",
                )
            case "mcp_tool_call":
                call = ToolCall(
                    id=call_id,
                    name=item["tool"],
                    provider_name=f"{item['server']}.{item['tool']}",
                    arguments=item["arguments"],
                )
                raw_result = item.get("result") or {}
                error = item.get("error")
                result = ToolResult.model_validate(
                    {
                        "call_id": call_id,
                        "content": raw_result.get("content")
                        or ([{"type": "text", "text": error["message"]}] if error else []),
                        "structuredContent": raw_result.get("structured_content"),
                        "_meta": raw_result.get("_meta"),
                        "isError": item["status"] == "failed",
                    }
                )
            case "web_search":
                call = ToolCall(
                    id=call_id,
                    name="web_search",
                    arguments={"query": item["query"], "action": item["action"]},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[
                        TextContent(
                            type="text",
                            text=json.dumps(item["action"], separators=(",", ":")),
                        )
                    ],
                    isError=False,
                )
            case _:
                raise ValueError(f"unsupported Codex tool item {item['type']!r}")

        self.run.record(
            ToolStep(
                call=call,
                result=result,
                extra={"codex_item": item},
                started_at=started_at,
                ended_at=ended_at,
            )
        )


class CodexCLIAgent(CLIAgent[CodexCLIConfig]):
    """Runs ``codex exec`` over SSH inside the environment workspace."""

    config_cls = CodexCLIConfig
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
        prompt: str,
        tools: list[Capability[MCPClient]],
        screens: list[Capability[RFBClient]],
    ) -> AsyncGenerator[CLILaunch]:
        connection = endpoint.connection if endpoint is not None else None
        env: dict[str, str] = {}
        args = [
            executable,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "--sandbox",
            # The workspace already isolates a guarded process; Codex's inner sandbox would
            # block the relay socket it needs.
            "danger-full-access" if connection is not None else self.config.sandbox,
            "--model",
            self.config.model,
        ]
        if self.config.reasoning_effort is not None:
            args.extend(
                ["-c", f"model_reasoning_effort={json.dumps(self.config.reasoning_effort)}"]
            )
        for index, capability in enumerate(tools):
            if capability.params["transport"] != "streamable-http":
                raise ValueError(
                    f"MCP server {capability.name!r} uses transport "
                    f"{capability.params['transport']!r}; "
                    "codex exec reaches only streamable-HTTP MCP servers"
                )
            if not _CODEX_SERVER_NAME.fullmatch(capability.name):
                raise ValueError(
                    f"MCP server name {capability.name!r} cannot be a codex config key; "
                    "use letters, digits, '_' and '-'"
                )
            # Codex runs inside the environment, where the server lives.
            args.extend(
                ["-c", f"mcp_servers.{capability.name}.url={json.dumps(capability.env_url)}"]
            )
            if trace_headers := get_trace_headers():
                args.extend(
                    [
                        "-c",
                        f"mcp_servers.{capability.name}.http_headers={_toml_table(trace_headers)}",
                    ]
                )
            if token := capability.params.get("auth_token"):
                # Codex reads the bearer token from a variable, which keeps it out of argv.
                env[f"HUD_MCP_TOKEN_{index}"] = token
                args.extend(
                    [
                        "-c",
                        f'mcp_servers.{capability.name}.bearer_token_env_var="HUD_MCP_TOKEN_{index}"',
                    ]
                )

        if endpoint is not None:
            env["INFERENCE_API_KEY"] = endpoint.key
            overrides = {
                "model_provider": "inference",
                "model_providers.inference.name": "Inference",
                "model_providers.inference.base_url": endpoint.url,
                "model_providers.inference.env_key": "INFERENCE_API_KEY",
                "model_providers.inference.wire_api": "responses",
            }
            for name, value in overrides.items():
                args.extend(["-c", f"{name}={json.dumps(value)}"])
            if endpoint.headers:
                headers = _toml_table(endpoint.headers)
                args.extend(["-c", f"model_providers.inference.http_headers={headers}"])

        args.append("-")
        # Injected credentials get a throwaway CODEX_HOME; otherwise an ambient login applies.
        if ssh.capability.params.get("shell", "bash") in WINDOWS_SHELLS:
            invocation = (
                f"& {powershell_quote(executable)} "
                f"{' '.join(powershell_quote(arg) for arg in args[1:])}; "
                "$hudExitCode=$LASTEXITCODE"
            )
            statements = [
                *(f"$env:{key}={powershell_quote(value)}" for key, value in env.items()),
                invocation,
            ]
            if endpoint is not None:
                statements = [
                    "$codexHome=Join-Path ([System.IO.Path]::GetTempPath()) "
                    "('hud-codex-' + [System.Guid]::NewGuid())",
                    "New-Item -ItemType Directory -Force -Path $codexHome | Out-Null",
                    "$env:CODEX_HOME=$codexHome",
                    *statements[:-1],
                    f"try {{ {invocation} }} finally {{ Remove-Item -Recurse -Force $codexHome }}",
                ]
            command = powershell(";".join([*statements, "exit $hudExitCode"]))
        else:
            env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
            cli = " ".join(shlex.quote(arg) for arg in args)
            statements = ['export PATH="$HOME/.local/bin:$PATH"', f"{env_prefix} {cli}".strip()]
            if connection is not None:
                # A guarded connection is bound to the launched process, so exec the CLI itself;
                # the sandbox is discarded after the rollout, so its CODEX_HOME needs no trap.
                statements = [
                    'codex_home=$(mktemp -d "${TMPDIR:-/tmp}/hud-codex.XXXXXX") || exit 1',
                    'export CODEX_HOME="$codex_home"',
                    statements[0],
                    f"exec env {env_prefix} {cli}",
                ]
            elif endpoint is not None:
                statements = [
                    'codex_home=$(mktemp -d "${TMPDIR:-/tmp}/hud-codex.XXXXXX") || exit 1',
                    "trap 'rm -rf -- \"$codex_home\"' EXIT",
                    'export CODEX_HOME="$codex_home"',
                    *statements,
                ]
            command = "; ".join(statements)

        events = CodexEvents(run, model=self.config.model, started_at=now_iso())
        yield CLILaunch(command, prompt, events.consume, events.finish)
