from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from hud.agents.types import AgentStep, FinishReason, ToolStep, Usage
from hud.types.content import (
    BlobResourceContents,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
    ToolCall,
    ToolResult,
)

if TYPE_CHECKING:
    from pydantic import AwareDatetime

    from hud.types.agent import Run

logger = logging.getLogger(__name__)

_FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "pause_turn": "tool_calls",
    "refusal": "refusal",
}


def agent_step(
    message: dict[str, Any], *, started_at: AwareDatetime, ended_at: AwareDatetime
) -> AgentStep:
    """The step for one assistant message in Claude Code's stream (an Anthropic message)."""
    blocks = message["content"]
    stop_reason = message["stop_reason"]
    if stop_reason is not None and stop_reason not in _FINISH_REASONS:
        raise ValueError(f"Claude Code reported an unknown stop_reason {stop_reason!r}")
    calls: list[ToolCall] = []
    for block in blocks:
        if block["type"] == "tool_use":
            cut_off = stop_reason == "max_tokens" and block is blocks[-1]
            arguments = json.dumps(block["input"]) if cut_off else block["input"]
            calls.append(ToolCall(id=block["id"], name=block["name"], arguments=arguments))
    refusal = None
    if stop_reason == "refusal" and (details := message.get("stop_details")):
        if details.get("explanation"):
            refusal = details["explanation"]
        elif details.get("category") is not None:
            refusal = f"This request was refused ({details['category']})."
    usage = message["usage"]
    cache_read = usage.get("cache_read_input_tokens")
    return AgentStep(
        content="".join(block["text"] for block in blocks if block["type"] == "text"),
        reasoning="\n".join(
            block["thinking"]
            for block in blocks
            if block["type"] == "thinking" and block.get("thinking")
        )
        or None,
        tool_calls=calls,
        model=message["model"],
        finish_reason=None if stop_reason is None else _FINISH_REASONS[stop_reason],
        refusal=refusal,
        usage=(
            None
            if stop_reason is None
            else Usage(
                prompt_tokens=usage["input_tokens"]
                + (usage.get("cache_creation_input_tokens") or 0)
                + (cache_read or 0),
                completion_tokens=usage["output_tokens"],
                cached_tokens=cache_read,
            )
        ),
        started_at=started_at,
        ended_at=ended_at,
    )


class ClaudeEvents:
    def __init__(self, run: Run, *, started_at: AwareDatetime) -> None:
        self.run = run
        self.agent_started_at = started_at
        self.response: dict[str, Any] = {}
        self.held: list[tuple[dict[str, Any], AwareDatetime]] = []
        self.called_at: dict[str, AwareDatetime] = {}
        self.pending_calls: dict[str, ToolCall] = {}
        self.saw_result = False
        self.error: str | None = None

    def consume(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        message = json.loads(line)
        received_at = datetime.now(UTC)
        if message.get("type") == "assistant":
            for block in message["message"]["content"]:
                if block["type"] == "tool_use":
                    self.called_at[block["id"]] = received_at
        match message:
            case {"type": "stream_event", "event": {"type": "message_start", "message": response}}:
                self.end_response()
                self.response = response
            case {"type": "stream_event", "event": {"type": "message_delta"} as event}:
                self.response.update(event["delta"])
                counts = {name: n for name, n in event["usage"].items() if n is not None}
                self.response["usage"].update(counts)
            case {"type": "stream_event", "event": {"type": "message_stop"}}:
                self.end_response()
            case {"type": "stream_event"}:
                pass
            case {"type": "assistant", "message": part} if part["id"] == self.response.get("id"):
                self.response["content"].extend(part["content"])
            case _ if self.response:
                self.held.append((message, received_at))
            case _:
                self.record(message, received_at)

    def end_response(self) -> None:
        """Record the response being streamed as one step, then what arrived in the meantime."""
        response, self.response = self.response, {}
        held, self.held = self.held, []
        if response.get("content"):
            self.record({"type": "assistant", "message": response}, datetime.now(UTC))
        for message, received_at in held:
            self.record(message, received_at)

    def record(self, message: dict[str, Any], received_at: AwareDatetime) -> None:
        match message.get("type"):
            case "system" if message.get("subtype") == "init":
                self.agent_started_at = received_at
            case "assistant":
                step = agent_step(
                    message["message"], started_at=self.agent_started_at, ended_at=received_at
                )
                if step.content:
                    self.run.trace.content = step.content
                self.run.record(step)
                blocks = message["message"]["content"]
                call_ids = [block["id"] for block in blocks if block["type"] == "tool_use"]
                self.pending_calls.update(zip(call_ids, step.tool_calls, strict=True))
            case "user":
                saw_result = False
                for block in message["message"]["content"]:
                    if block["type"] != "tool_result":
                        continue
                    call_id = block["tool_use_id"]
                    call = self.pending_calls.pop(call_id)

                    raw_result = block.get("content")
                    raw_items = raw_result if isinstance(raw_result, list) else [raw_result]
                    content: list[ContentBlock] = []
                    for index, item in enumerate(raw_items):
                        if isinstance(item, str):
                            content.append(TextContent(text=item))
                            continue
                        match item["type"]:
                            case "text":
                                content.append(TextContent(text=item["text"]))
                            case "image":
                                source = item["source"]
                                content.append(
                                    ImageContent(
                                        data=source["data"],
                                        mime_type=source["media_type"],
                                    )
                                )
                            case "document" if item["source"]["type"] in ("base64", "text"):
                                source = item["source"]
                                uri = f"document://{call_id}/{index}"
                                resource: TextResourceContents | BlobResourceContents = (
                                    BlobResourceContents(
                                        uri=uri,
                                        mime_type=source.get("media_type"),
                                        blob=source["data"],
                                    )
                                    if source["type"] == "base64"
                                    else TextResourceContents(
                                        uri=uri,
                                        mime_type=source.get("media_type"),
                                        text=source["data"],
                                    )
                                )
                                content.append(EmbeddedResource(resource=resource))
                            case kind:
                                logger.warning("unsupported Claude tool result block: %s", kind)
                                content.append(TextContent(text=f"[unsupported {kind} block]"))

                    self.run.record(
                        ToolStep(
                            call=call,
                            result=ToolResult(
                                content=content,
                                is_error=bool(block.get("is_error")),
                            ),
                            started_at=self.called_at[call_id],
                            ended_at=received_at,
                        )
                    )
                    saw_result = True
                if saw_result:
                    self.agent_started_at = received_at
            case "result":
                self.saw_result = True
                trace = self.run.trace
                result = message.get("result")
                if isinstance(result, str):
                    trace.content = result
                if message.get("is_error"):
                    self.error = trace.content or "claude CLI reported an error"
                for key in (
                    "subtype",
                    "session_id",
                    "duration_ms",
                    "duration_api_ms",
                    "stop_reason",
                    "num_turns",
                    "total_cost_usd",
                ):
                    if (value := message.get(key)) is not None:
                        trace.extra[key] = value

    def finish(self, returncode: int, stderr: str) -> None:
        """Fail the rollout unless the CLI delivered a complete terminal result."""
        trace = self.run.trace
        if returncode != 0:
            trace.extra["returncode"] = returncode

        reported = stderr.strip()
        if self.error is not None:
            error = self.error
        elif not self.saw_result:
            error = reported or (
                f"claude CLI exited with return code {returncode}"
                if returncode != 0
                else "claude CLI exited without a result event"
            )
        elif returncode != 0 and reported:
            error = reported
        elif self.pending_calls:
            missing = ", ".join(sorted(self.pending_calls))
            error = f"claude CLI exited without results for tool calls: {missing}"
        else:
            error = None

        if error is not None and stderr:
            trace.extra["stderr"] = stderr
        if error is not None:
            raise RuntimeError(error)
