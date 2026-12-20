"""GeminiAgent — ``ToolAgent`` over Google's Gemini Generate Content API."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING, Any, cast

from google.genai import types as genai_types

from hud.agents.tool_agent import RunState, ToolAgent
from hud.agents.types import AgentStep, Citation, GeminiConfig, Usage
from hud.types import ImageContent, PromptMessage, TextContent, ToolCall, ToolResult, VideoContent
from hud.utils import gateway

if TYPE_CHECKING:
    from google import genai


from .settings import gemini_agent_settings
from .tools.coding import GeminiEditTool, GeminiShellTool, GeminiWriteTool
from .tools.computer import GeminiComputerTool
from .tools.filesystem import GeminiGlobTool, GeminiListTool, GeminiReadTool, GeminiSearchTool
from .tools.mcp_proxy import GeminiMCPProxyTool

logger = logging.getLogger(__name__)


def _bound_text(text: str, limit: int) -> str:
    """Keep ``limit`` characters of ``text``, mostly its tail, and tell the model what was cut."""
    if limit <= 0 or len(text) <= limit:
        return text
    head_chars = limit // 5
    tail_chars = limit - head_chars
    omitted = len(text) - limit
    return (
        f"Output too large: showing the first {head_chars} and last {tail_chars} "
        f"characters, {omitted} omitted. Re-run scoped to the part you need.\n"
        f"{text[:head_chars]}\n\n"
        f"... [{omitted} characters omitted] ...\n\n"
        f"{text[-tail_chars:]}"
    )


class GeminiAgent(ToolAgent[genai_types.Content, GeminiConfig]):
    """Gemini agent. Drives SSH (coding/filesystem), RFB (computer), and MCP capabilities."""

    config_cls = GeminiConfig
    supports_video = True
    tool_catalog = (
        GeminiShellTool,
        GeminiEditTool,
        GeminiWriteTool,
        GeminiReadTool,
        GeminiSearchTool,
        GeminiGlobTool,
        GeminiListTool,
        GeminiComputerTool,
        GeminiMCPProxyTool,
    )
    _deprecated_as = ("`GeminiAgent`", "hud v0.7.0 has no Gemini agent")

    def __init__(self, config: GeminiConfig | None = None) -> None:
        super().__init__(config)
        config = self.config

        model_client = config.model_client
        if model_client is None:
            model_client = gateway.build_model_client("gemini", gateway=config.gateway)

        self.gemini_client: genai.Client = cast("genai.Client", model_client)
        self.temperature = config.temperature
        self.top_p = config.top_p
        self.top_k = config.top_k
        self.max_output_tokens = config.max_output_tokens
        self.thinking_level = config.thinking_level
        self.include_thoughts = config.include_thoughts
        self.max_tool_result_chars = config.max_tool_result_chars
        self.max_recent_turn_with_screenshots = (
            gemini_agent_settings.MAX_RECENT_TURN_WITH_SCREENSHOTS
        )

    async def _initialize_state(
        self, *, prompt: list[PromptMessage]
    ) -> RunState[genai_types.Content]:
        return RunState(messages=self._initial_messages(prompt))

    def _format_message(self, role: str, text: str) -> genai_types.Content:
        # Gemini uses "model" for the assistant role.
        return genai_types.Content(
            role="model" if role == "assistant" else "user",
            parts=[genai_types.Part(text=text)],
        )

    def _format_result(
        self,
        call: ToolCall,
        result: ToolResult,
        state: RunState[genai_types.Content],
    ) -> genai_types.Content | None:
        text = next(
            (c.text for c in result.content if isinstance(c, TextContent)),
            None,
        )
        if text is not None:
            text = _bound_text(text, self.max_tool_result_chars)
        response: dict[str, Any] = (
            {"error": text or "Tool execution failed"} if result.isError else {"success": True}
        )
        if text is not None and not result.isError:
            response["output"] = text

        parts: list[genai_types.FunctionResponsePart] = [
            genai_types.FunctionResponsePart(
                inline_data=genai_types.FunctionResponseBlob(
                    mime_type=block.mimeType or "image/png",
                    data=base64.b64decode(block.data),
                ),
            )
            for block in result.content
            if isinstance(block, ImageContent)
        ]

        return genai_types.Content(
            role="user",
            parts=[
                genai_types.Part(
                    function_response=genai_types.FunctionResponse(
                        name=call.provider_name or call.name,
                        response=response,
                        parts=parts or None,
                    ),
                ),
                *(
                    genai_types.Part(
                        inline_data=genai_types.Blob(
                            mime_type=block.mimeType, data=base64.b64decode(block.data)
                        ),
                        video_metadata=genai_types.VideoMetadata(
                            fps=min(stamp["fps"], 24)
                            if (stamp := (block.meta or {}).get("hud/video"))
                            else None
                        ),
                    )
                    for block in result.content
                    if isinstance(block, VideoContent)
                ),
            ],
        )

    async def get_response(
        self,
        state: RunState[genai_types.Content],
        *,
        system_prompt: str | None = None,
        citations_enabled: bool = False,
    ) -> AgentStep:
        messages = state.messages

        # Drop screenshots from older computer tool turns.
        computer_tool = self._find_computer_tool(state)
        computer_actions = computer_tool.actions if computer_tool is not None else frozenset()
        screenshot_turns: list[list[genai_types.FunctionResponse]] = []
        for content in reversed(messages):
            if content.role != "user":
                continue
            turn_responses: list[genai_types.FunctionResponse] = []
            for part in content.parts or []:
                fr = part.function_response
                if fr is not None and fr.parts and fr.name in computer_actions:
                    turn_responses.append(fr)
            if turn_responses:
                screenshot_turns.append(turn_responses)
        for old_turn in screenshot_turns[self.max_recent_turn_with_screenshots :]:
            for fr in old_turn:
                fr.parts = None
        clip_turns = [c for c in reversed(messages) if any(p.video_metadata for p in c.parts or [])]
        for content in clip_turns[self.max_recent_turn_with_screenshots :]:
            content.parts = [p for p in content.parts or [] if p.video_metadata is None]

        provider_tools = cast("genai_types.ToolListUnion", list(state.params))
        if citations_enabled and not any(getattr(t, "google_search", None) for t in state.params):
            provider_tools = [
                *list(provider_tools),
                genai_types.Tool(google_search=genai_types.GoogleSearch()),
            ]

        thinking_config = None
        if self.thinking_level is not None or self.include_thoughts:
            thinking_config = genai_types.ThinkingConfig(
                thinking_level=genai_types.ThinkingLevel(self.thinking_level.upper())
                if self.thinking_level is not None
                else None,
                include_thoughts=self.include_thoughts,
            )

        generate_config = genai_types.GenerateContentConfig(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_output_tokens=self.max_output_tokens,
            tools=provider_tools,
            system_instruction=system_prompt,
            thinking_config=thinking_config,
        )

        stream = await self.gemini_client.aio.models.generate_content_stream(
            model=self.config.model,
            contents=cast("Any", messages),
            config=generate_config,
        )
        # The turn keeps every streamed part as received: thought signatures belong to the
        # parts they arrive on, including empty text parts.
        parts: list[genai_types.Part] = []
        candidate_seen = False
        model_version: str | None = None
        usage_meta: genai_types.GenerateContentResponseUsageMetadata | None = None
        grounding_meta: genai_types.GroundingMetadata | None = None
        finish_reason: genai_types.FinishReason | None = None
        async for chunk in stream:
            model_version = chunk.model_version or model_version
            if chunk.usage_metadata is not None:
                usage_meta = chunk.usage_metadata
            if not chunk.candidates:
                continue
            candidate_seen = True
            candidate = chunk.candidates[0]
            if candidate.content is not None and candidate.content.parts:
                parts.extend(candidate.content.parts)
            if candidate.grounding_metadata is not None:
                grounding_meta = candidate.grounding_metadata
            if candidate.finish_reason is not None:
                finish_reason = candidate.finish_reason
        if not candidate_seen:
            raise RuntimeError(f"Gemini returned no candidates for model {self.config.model}")
        if parts:
            messages.append(genai_types.Content(role="model", parts=parts))

        result = AgentStep(content="", done=True)
        result.model = model_version or self.config.model
        if usage_meta is not None:
            result.usage = Usage(
                prompt_tokens=usage_meta.prompt_token_count,
                completion_tokens=usage_meta.candidates_token_count,
                cached_tokens=usage_meta.cached_content_token_count,
            )
        text_parts: list[str] = []
        thought_parts: list[str] = []

        for part in parts:
            function_call = part.function_call
            if function_call is not None:
                tc = self._make_tool_call(function_call, computer_tool)
                result.tool_calls.append(tc)
                result.done = False
                continue
            if part.text:
                if part.thought is True:
                    thought_parts.append(part.text)
                else:
                    text_parts.append(part.text)

        result.content = "".join(text_parts)
        if thought_parts:
            result.reasoning = "".join(thought_parts)

        if grounding_meta is not None:
            result.citations = _grounding_citations(grounding_meta)

        if finish_reason is not None:
            result.finish_reason = finish_reason.name
            if result.finish_reason == "MALFORMED_FUNCTION_CALL":
                result.error = "Provider returned a malformed function call"
                result.stop_reason = "malformed_tool_call"

        return result

    def _find_computer_tool(
        self,
        state: RunState[genai_types.Content],
    ) -> GeminiComputerTool | None:
        for tool in state.tools.values():
            if isinstance(tool, GeminiComputerTool):
                return tool
        return None

    def _make_tool_call(
        self,
        function_call: genai_types.FunctionCall,
        computer_tool: GeminiComputerTool | None,
    ) -> ToolCall:
        name = function_call.name or ""
        arguments = dict(function_call.args) if function_call.args else {}
        if computer_tool is not None and name in computer_tool.actions:
            return ToolCall(
                name=computer_tool.name,
                arguments={"action": name, **arguments},
                provider_name=name,
            )
        return ToolCall(name=name, arguments=arguments)


def _grounding_citations(grounding_meta: genai_types.GroundingMetadata) -> list[Citation]:
    citations: list[Citation] = []
    chunk_sources: list[tuple[str, str | None]] = []
    for chunk in grounding_meta.grounding_chunks or []:
        if chunk.web is None:
            chunk_sources.append(("", None))
        else:
            chunk_sources.append((chunk.web.uri or "", chunk.web.title))

    seen_chunk_indices: set[int] = set()
    for support in grounding_meta.grounding_supports or []:
        segment = support.segment
        segment_text = segment.text or "" if segment else ""
        start_idx = segment.start_index if segment else None
        end_idx = segment.end_index if segment else None
        for idx in support.grounding_chunk_indices or []:
            seen_chunk_indices.add(idx)
            source, title = chunk_sources[idx] if 0 <= idx < len(chunk_sources) else ("", None)
            citations.append(
                Citation(
                    type="grounding",
                    text=segment_text,
                    source=source,
                    title=title,
                    start_index=start_idx,
                    end_index=end_idx,
                )
            )

    for idx, (source, title) in enumerate(chunk_sources):
        if idx not in seen_chunk_indices and source:
            citations.append(Citation(type="grounding", text="", source=source, title=title))
    return citations
