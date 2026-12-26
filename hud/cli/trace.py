from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import UUID

import typer
from pydantic import AliasChoices, BaseModel, Field
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from hud.cli import CLI, CliError
from hud.cli.hud_console import HUDConsole
from hud.telemetry import trace_dir
from hud.telemetry.span import (
    PAYLOAD_ATTRIBUTE,
    SCHEMA_ATTRIBUTE,
    TRACE_ROOT_SCHEMA,
    normalize_trace_id,
)
from hud.types.content import ToolCall
from hud.types.trace import Step, TaskCall
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from pathlib import Path

hud_console = HUDConsole()


class _Events(BaseModel):
    events: list[dict[str, Any]]
    status: str
    reward: float | None = None


class _Block(BaseModel):
    text: str | None = None


class _Message(BaseModel):
    content: _Block


class _UserStep(BaseModel):
    messages: list[_Message]

    def event(self) -> dict[str, Any]:
        texts = [m.content.text for m in self.messages if m.content.text is not None]
        return {"kind": "user_message", "text": "\n\n".join(texts)}


class _AgentStep(BaseModel):
    content: str | None = None
    reasoning: str | None = None
    finish_reason: str | None = None
    refusal: str | None = None
    tool_calls: list[ToolCall] = []

    def event(self) -> dict[str, Any]:
        return {
            "kind": "agent_message",
            "text": self.content,
            "reasoning": self.reasoning,
            "finish_reason": self.finish_reason,
            "refusal": self.refusal,
            "tool_calls": [
                {"tool_call_id": call.id, "name": call.name, "arguments": call.arguments or {}}
                for call in self.tool_calls
            ],
        }


class _ToolResult(BaseModel):
    content: list[_Block]
    is_error: bool = Field(default=False, validation_alias=AliasChoices("is_error", "isError"))


class _ToolStep(BaseModel):
    call: ToolCall
    result: _ToolResult | None = None
    error: str | None = None

    def event(self) -> dict[str, Any]:
        blocks = self.result.content if self.result else []
        text = "\n".join(block.text for block in blocks if block.text is not None)
        failed = self.result is not None and self.result.is_error
        return {
            "kind": "tool_call",
            "method": "tools/call",
            "tool_call_id": self.call.id,
            "tool_name": self.call.name,
            "arguments": self.call.arguments or {},
            "result_text": None if failed else text or None,
            "error": self.error or ((text or "tool error (no message)") if failed else None),
        }


class _TaskStep(BaseModel):
    task_call: TaskCall
    error: str | None = None

    def event(self) -> dict[str, Any]:
        task = self.task_call
        return {
            "kind": f"scenario_{task.phase}",
            "name": task.name,
            "arguments": task.arguments,
            "result": task.result,
            "error": self.error,
        }


_STEPS = {"user": _UserStep, "agent": _AgentStep, "tool": _ToolStep, "task": _TaskStep}


trace_app = CLI(
    name="trace",
    help="Inspect a rollout trace.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@trace_app.command(
    "get",
    help="""Render the turns and tool calls for one rollout.

    Reads the local trace file (HUD_TRACE_DIR, ~/.hud/traces by default), else
    the HUD platform.

    [not dim]Examples:
        hud trace get <trace-id>
        hud trace get <trace-id> --json[/not dim]""",
)
def get_command(
    trace_id: str = typer.Argument(..., help="Trace ID (UUID or 32-hex OTel id)"),
) -> Any:
    otel_id = normalize_trace_id(trace_id)
    local = directory / f"{otel_id}.jsonl" if (directory := trace_dir()) else None

    events: list[dict[str, Any]]
    if local is not None and local.exists():
        source = f"local ({local})"
        events = _local_events(local)
    else:
        source = "platform"
        try:
            trace = PlatformClient.from_settings().get(f"/trace/{trace_id}/events", _Events)
        except HudRequestError as exc:
            raise CliError.from_http(exc, resource="Trace", input={"trace_id": trace_id}) from exc
        events = [
            *trace.events,
            {"kind": "outcome", "status": trace.status, "reward": trace.reward},
        ]

    if not events:
        hud_console.stdout.print("[yellow]No events found for this trace.[/yellow]")
        return events
    hud_console.stdout.print(
        Panel.fit(f"[bold cyan]Trace[/bold cyan] [dim]{trace_id}[/dim]", border_style="cyan")
    )
    hud_console.stdout.print(f"[dim]Source: {source}[/dim]\n")

    turn = 0
    for event in events:
        kind = event.get("kind")
        if kind == "agent_message":
            turn += 1
            hud_console.stdout.print(Rule(f"[cyan]Turn {turn} — agent[/cyan]", style="cyan"))
            if event.get("reasoning"):
                hud_console.stdout.print(Text(event["reasoning"], style="dim italic"))
            if event.get("text"):
                hud_console.stdout.print(Text(str(event["text"])))
            for call in event.get("tool_calls") or []:
                shown = call.get("arguments") or {}
                if not isinstance(shown, str):
                    shown = ", ".join(f"{key}={value!r}" for key, value in shown.items())
                hud_console.stdout.print(
                    Text.assemble("  ", ("→", "green"), " ", (call["name"], "bold"), f"({shown})")
                )
            if event.get("error"):
                hud_console.stdout.print(Text(f"  error: {event['error']}", style="red"))
        elif kind == "tool_call":
            name = event.get("tool_name") or "?"
            if event.get("error"):
                hud_console.stdout.print(Text(f"  ✗ {name}: {event['error']}", style="red"))
            else:
                hud_console.stdout.print(Text(f"  {name} →", style="dim"))
                for line in (event.get("result_text") or "").splitlines():
                    hud_console.stdout.print(Text(f"    {line}"))
        elif kind == "outcome":
            hud_console.stdout.print(Rule("[cyan]Outcome[/cyan]", style="cyan"))
            hud_console.stdout.print(
                Text(f"{event.get('status')}, reward {event.get('reward')}", style="bold")
            )
            if event.get("error"):
                hud_console.stdout.print(Text(f"  error: {event['error']}", style="red"))

    web = PlatformClient.from_settings().web_url
    hud_console.stdout.print(f"\n[dim]View: {web}/trace/{UUID(otel_id)}[/dim]")
    return events


def _local_events(path: Path) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    incomplete = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            spans.append(json.loads(line))
        except json.JSONDecodeError:
            incomplete += 1
    if incomplete:
        hud_console.warning(f"Skipped {incomplete} incomplete span record(s) in {path}")

    events: list[dict[str, Any]] = []
    outcome: dict[str, Any] | None = None
    for span in sorted(spans, key=lambda s: s.get("start_time", "")):
        attrs = span.get("attributes", {})
        payload = attrs.get(PAYLOAD_ATTRIBUTE)
        if not isinstance(payload, dict):
            continue
        schema = attrs.get(SCHEMA_ATTRIBUTE)
        if schema in (TRACE_ROOT_SCHEMA, "hud.trace.v1"):
            timed_out = schema == "hud.trace.v1" and payload.get("stop_reason") == "timeout"
            outcome = {
                "kind": "outcome",
                "status": "timeout" if timed_out else payload.get("status"),
                "reward": payload.get("reward"),
                "error": payload.get("error"),
            }
        elif schema in (Step.schema_tag, "hud.step.v1"):
            step = _STEPS.get(payload["source"])
            if step is None:
                continue
            events.append(
                {
                    "id": span.get("span_id"),
                    "started_at": payload.get("started_at") or span.get("start_time"),
                    "ended_at": payload.get("ended_at") or span.get("end_time"),
                    **step.model_validate(payload).event(),
                }
            )
    return [*events, outcome] if outcome is not None else events
