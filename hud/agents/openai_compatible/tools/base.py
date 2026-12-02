"""Chat Completions tool params and tool-result messages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias, cast

from hud.agents.tools.base import provider_tool_name
from hud.types import ImageContent, TextContent, Tool

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

    from hud.types import ToolCall, ToolResult

OpenAICompatibleToolParam: TypeAlias = "ChatCompletionToolParam"


def format_chat_result(
    call: ToolCall,
    result: ToolResult,
) -> ChatCompletionMessageParam | list[ChatCompletionMessageParam]:
    text_parts: list[str] = []
    image_parts: list[dict[str, Any]] = []
    items: list[Any] = list(result.content)
    if not result.content and result.structuredContent:
        items = [result.structuredContent.get("result", result.content)]

    for item in items:
        if isinstance(item, dict):
            item_dict = cast("dict[str, Any]", item)
            if item_dict.get("type") == "text":
                text_parts.append(str(item_dict.get("text", "")))
            elif item_dict.get("type") == "image":
                mime_type = str(item_dict.get("mimeType", "image/png"))
                data = str(item_dict.get("data", ""))
                image_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{data}"},
                    }
                )
        elif isinstance(item, TextContent):
            text_parts.append(item.text)
        elif isinstance(item, ImageContent):
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{item.mimeType};base64,{item.data}"},
                }
            )

    tool_message = cast(
        "ChatCompletionMessageParam",
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": "".join(text_parts) if text_parts else "Tool executed successfully",
        },
    )
    if not image_parts:
        return tool_message
    return [
        tool_message,
        cast(
            "ChatCompletionMessageParam",
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Tool returned the following:"},
                    *image_parts,
                ],
            },
        ),
    ]


def limit_images(
    messages: list[ChatCompletionMessageParam], limit: int | None
) -> list[ChatCompletionMessageParam]:
    """``messages`` with all but the newest ``limit`` images replaced by a text note."""
    if limit is None:
        return messages

    kept = 0
    limited = list(messages)
    for index in range(len(limited) - 1, -1, -1):
        content = limited[index].get("content")
        if not isinstance(content, list):
            continue
        parts: list[dict[str, Any]] = []
        for part in reversed(cast("list[dict[str, Any]]", content)):
            if part.get("type") == "image_url":
                kept += 1
                if kept > limit:
                    part = {
                        "type": "text",
                        "text": "[Earlier tool-result image omitted by image-history policy.]",
                    }
            parts.append(part)
        parts.reverse()
        limited[index] = cast("ChatCompletionMessageParam", {**limited[index], "content": parts})
    return limited


def _sanitize_schema_for_openai(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert MCP JSON Schema to the OpenAI-compatible chat tool subset."""
    sanitized: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "anyOf" and isinstance(value, list):
            any_of = cast("list[Any]", value)
            non_null = [
                cast("dict[str, Any]", item)
                for item in any_of
                if isinstance(item, dict) and cast("dict[str, Any]", item).get("type") != "null"
            ]
            if non_null:
                sanitized.update(_sanitize_schema_for_openai(non_null[0]))
            else:
                sanitized["type"] = "string"
        elif key == "prefixItems" and isinstance(value, list):
            # The subset has no tuples or unions: the items are typed only when every
            # position shares one type.
            sanitized["type"] = "array"
            item_types = [
                cast("dict[str, Any]", item).get("type") if isinstance(item, dict) else None
                for item in cast("list[Any]", value)
            ]
            first = item_types[0] if item_types else None
            if first is not None and all(item_type == first for item_type in item_types):
                sanitized["items"] = {"type": first}
        elif key == "properties" and isinstance(value, dict):
            sanitized[key] = {
                k: _sanitize_schema_for_openai(cast("dict[str, Any]", v))
                for k, v in cast("dict[str, Any]", value).items()
                if isinstance(v, dict)
            }
        elif key == "items" and isinstance(value, dict):
            sanitized[key] = _sanitize_schema_for_openai(cast("dict[str, Any]", value))
        elif key in (
            "type",
            "description",
            "enum",
            "required",
            "default",
            "minimum",
            "maximum",
            "minItems",
            "maxItems",
        ):
            sanitized[key] = value
    return sanitized or {"type": "object"}


def openai_compatible_tool_param(
    tool: Tool,
    *,
    name: str | None = None,
) -> OpenAICompatibleToolParam:
    parameters = tool.inputSchema
    sanitized: dict[str, Any] = (
        _sanitize_schema_for_openai(parameters)
        if parameters
        else {"type": "object", "properties": {}}
    )
    return {
        "type": "function",
        "function": {
            "name": name or provider_tool_name(tool.name),
            "description": tool.description or f"Call {tool.name}",
            "parameters": sanitized,
        },
    }
