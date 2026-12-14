"""OpenAIAgent — ``ToolAgent`` over OpenAI's Responses API."""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from openai import AsyncOpenAI, Omit
from openai.types.responses import (
    ResponseIncludable,
    ResponseInputParam,
    ResponseInputTextParam,
    ResponseOutputText,
    ToolParam,
)
from openai.types.responses.easy_input_message_param import EasyInputMessageParam
from openai.types.responses.response_input_param import (
    ComputerCallOutput,
    Message,
    ResponseInputItemParam,
)

from hud.agents.tool_agent import DegenerateTurnError, RunState, ToolAgent
from hud.agents.tools.base import result_text
from hud.agents.tools.hosted import defer_past_threshold
from hud.agents.types import AgentStep, Citation, OpenAIConfig, Usage
from hud.types import ToolCall, ToolResult, VideoContent
from hud.utils import gateway

from .tools.base import format_openai_result
from .tools.coding import OpenAIShellTool, shell_output
from .tools.computer import OpenAIComputerTool, last_image_content
from .tools.hosted import OpenAIToolSearchTool, OpenAIVideoReadTool
from .tools.mcp_proxy import OpenAIMCPProxyTool

if TYPE_CHECKING:
    from hud.eval.run import Run
    from hud.types import PromptMessage
logger = logging.getLogger(__name__)


class EmptyShellCallError(DegenerateTurnError):
    """The model emitted a shell_call with an empty ``commands`` array.

    OpenAI returns 500 for every request continuing from such a turn, so it is rejected before
    its response id is committed.
    """


@dataclass
class OpenAIRunState(RunState[ResponseInputItemParam]):
    last_response_id: str | None = None
    message_cursor: int = 0
    clips: list[VideoContent] = field(default_factory=list[VideoContent])
    file_ids: list[str] = field(default_factory=list[str])


class OpenAIAgent(ToolAgent[ResponseInputItemParam, OpenAIConfig]):
    """OpenAI agent using the Responses API. Drives SSH, RFB, and MCP capabilities."""

    config_cls = OpenAIConfig
    supports_video = True
    tool_catalog = (
        OpenAIShellTool,
        OpenAIComputerTool,
        OpenAIMCPProxyTool,
    )
    _deprecated_as = (
        "`OpenAIAgent`",
        "use `CodexCLIAgent` (agent type `codex_cli`), which agent type `openai` becomes",
    )

    def __init__(self, config: OpenAIConfig | None = None) -> None:
        super().__init__(config)
        config = self.config

        model_client = config.model_client
        if model_client is None:
            model_client = gateway.build_model_client("openai", gateway=config.gateway)

        self.openai_client: AsyncOpenAI = cast("AsyncOpenAI", model_client)
        self._model = config.model
        self.max_output_tokens = config.max_output_tokens
        self.temperature = config.temperature
        self.reasoning = config.reasoning
        self.tool_choice = config.tool_choice
        self.parallel_tool_calls = config.parallel_tool_calls
        self.text = config.text
        self.truncation: Literal["auto", "disabled"] | None = config.truncation

    async def _initialize_state(self, *, prompt: list[PromptMessage]) -> OpenAIRunState:
        return OpenAIRunState(messages=self._initial_messages(prompt))

    def _format_message(self, role: str, text: str) -> ResponseInputItemParam:
        return cast(
            "ResponseInputItemParam",
            EasyInputMessageParam(
                role="assistant" if role == "assistant" else "user",
                content=[ResponseInputTextParam(type="input_text", text=text)],
            ),
        )

    async def _loop(self, run: Run, state: RunState[ResponseInputItemParam]) -> None:
        try:
            await super()._loop(run, state)
        finally:
            for file_id in cast("OpenAIRunState", state).file_ids:
                try:
                    await self.openai_client.files.delete(file_id)
                except Exception as exc:
                    logger.warning("could not delete uploaded clip %s: %s", file_id, exc)

    def _format_result(
        self,
        call: ToolCall,
        result: ToolResult,
        state: RunState[ResponseInputItemParam],
    ) -> ResponseInputItemParam | list[ResponseInputItemParam] | None:
        tool = state.tools.get(call.name)
        cast("OpenAIRunState", state).clips.extend(
            block for block in result.content if isinstance(block, VideoContent)
        )
        result = result.model_copy(
            update={"content": [b for b in result.content if not isinstance(b, VideoContent)]}
        )

        if isinstance(tool, OpenAIComputerTool):
            screenshot = last_image_content(result)
            if screenshot is None:
                raise RuntimeError(
                    f"Computer tool result missing screenshot for call {call.id}: "
                    f"{result_text(result)}"
                )
            output = ComputerCallOutput(
                type="computer_call_output",
                call_id=call.id,
                output=cast(
                    "Any",
                    {
                        "type": "computer_screenshot",
                        "image_url": (
                            f"data:{screenshot.mimeType or 'image/png'};base64,{screenshot.data}"
                        ),
                        "detail": "original",
                    },
                ),
            )
            checks = (call.model_extra or {}).get("pending_safety_checks")
            if isinstance(checks, list):
                acknowledged: list[Any] = []
                for raw_check in cast("list[Any]", checks):
                    if hasattr(raw_check, "model_dump"):
                        acknowledged.append(raw_check.model_dump())
                    elif isinstance(raw_check, dict):
                        acknowledged.append(raw_check)
                if acknowledged:
                    output["acknowledged_safety_checks"] = acknowledged
            if result.isError:
                return [
                    output,
                    self._format_message(
                        "user",
                        f"Computer call {call.id} stopped with an error. "
                        "Remaining actions in this call were not executed.\n"
                        f"{result_text(result)}",
                    ),
                ]
            return output

        if isinstance(tool, OpenAIShellTool):
            structured = (
                result.structuredContent if isinstance(result.structuredContent, dict) else {}
            )
            output_list = structured.get("output")
            if not isinstance(output_list, list):
                text = result_text(result)
                output_list = [shell_output("", text, 1 if result.isError else 0)]
            response: dict[str, Any] = {
                "type": "shell_call_output",
                "call_id": call.id,
                "status": "completed",
                "output": output_list,
            }
            max_output_length = structured.get("max_output_length")
            if isinstance(max_output_length, int):
                response["max_output_length"] = max_output_length
            return cast("ResponseInputItemParam", response)

        return format_openai_result(call, result)

    def _defer_for_tool_search(self, tools: list[ToolParam]) -> list[ToolParam]:
        """Defer function tools to tool search once there are more than its threshold."""
        search = next(
            (
                hosted
                for hosted in self.config.hosted_tools
                if isinstance(hosted, OpenAIToolSearchTool) and hosted.supports_model(self._model)
            ),
            None,
        )
        if search is None:
            return tools
        return defer_past_threshold(
            tools, search.threshold, lambda tool: tool.get("type") == "function"
        )

    async def get_response(
        self,
        state: RunState[ResponseInputItemParam],
        *,
        system_prompt: str | None = None,
        citations_enabled: bool = False,
    ) -> AgentStep:
        oai_state = cast("OpenAIRunState", state)
        messages = oai_state.messages
        while oai_state.clips:
            clip = oai_state.clips.pop(0)
            uploaded = await self.openai_client.files.create(
                file=("clip.mp4", base64.b64decode(clip.data), clip.mimeType), purpose="user_data"
            )
            oai_state.file_ids.append(uploaded.id)
            reference = {
                "type": "input_video_reference",
                "execution": "server",
                "file_id": uploaded.id,
            }
            messages.append(
                cast("ResponseInputItemParam", {"role": "user", "content": [reference]})
            )
        new_items: ResponseInputParam = messages[oai_state.message_cursor :]
        if not new_items:
            if oai_state.last_response_id is None:
                new_items = [
                    Message(
                        role="user",
                        content=[ResponseInputTextParam(type="input_text", text="")],
                    ),
                ]
            else:
                return AgentStep(content="", done=True)

        include_param: list[ResponseIncludable] | Omit = Omit()
        if citations_enabled:
            include_param = ["web_search_call.action.sources"]

        tools = list(state.params)
        if self.config.video_clips:
            tools.append(OpenAIVideoReadTool().to_params())
        effective_tools = self._defer_for_tool_search(tools)

        response = await self.openai_client.responses.create(
            model=self._model,
            input=new_items,
            instructions=system_prompt,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            text=self.text if self.text is not None else Omit(),
            tool_choice=self.tool_choice if self.tool_choice is not None else Omit(),
            parallel_tool_calls=self.parallel_tool_calls,
            reasoning=self.reasoning if self.reasoning is not None else Omit(),
            tools=effective_tools if effective_tools else Omit(),
            previous_response_id=(
                oai_state.last_response_id if oai_state.last_response_id is not None else Omit()
            ),
            prompt_cache_key=self.config.prompt_cache_key,
            truncation=self.truncation if self.truncation is not None else Omit(),
            include=include_param,
        )

        empty_shell_calls = [
            item.call_id
            for item in response.output
            if item.type == "shell_call" and item.action.to_dict().get("commands") == []
        ]
        if empty_shell_calls:
            raise EmptyShellCallError(
                f"Model emitted shell_call(s) with an empty commands array "
                f"({', '.join(empty_shell_calls)}); continuing from response {response.id} "
                "would fail with OpenAI 500s, so it was not committed to the run state."
            )

        oai_state.last_response_id = response.id
        oai_state.message_cursor = len(messages)

        text_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        citations: list[Citation] = []
        tool_calls: list[ToolCall] = []

        for item in response.output:
            match item.type:
                case "message":
                    for content_block in item.content:
                        if not isinstance(content_block, ResponseOutputText):
                            continue
                        if content_block.text:
                            text_chunks.append(content_block.text)
                        for ann in content_block.annotations or []:
                            match ann.type:
                                case "url_citation":
                                    citations.append(
                                        Citation(
                                            type="url_citation",
                                            text=ann.title,
                                            source=ann.url,
                                            title=ann.title,
                                            start_index=ann.start_index,
                                            end_index=ann.end_index,
                                        )
                                    )
                                case "file_citation":
                                    citations.append(
                                        Citation(
                                            type="file_citation",
                                            text=ann.filename,
                                            source=ann.file_id,
                                            title=ann.filename,
                                        )
                                    )
                                case _:
                                    continue
                case "reasoning":
                    reasoning_chunks.append(
                        "".join(summary.text for summary in item.summary),
                    )
                case "function_call":
                    fn_arguments: dict[str, Any] | str
                    try:
                        parsed = json.loads(item.arguments or "{}")
                        fn_arguments = (
                            cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else {}
                        )
                    except json.JSONDecodeError as e:
                        logger.warning("Malformed tool-call arguments for %s: %s", item.name, e)
                        fn_arguments = item.arguments
                    tool_calls.append(
                        ToolCall(name=item.name or "", arguments=fn_arguments, id=item.call_id)
                    )
                case "computer_call":
                    if item.actions:
                        arguments = {"actions": [a.to_dict() for a in item.actions]}
                    elif item.action is not None:
                        arguments = item.action.to_dict()
                    else:
                        arguments = {"actions": []}
                    call_dict: dict[str, Any] = {
                        "name": "computer",
                        "arguments": arguments,
                        "id": item.call_id,
                    }
                    if item.pending_safety_checks:
                        call_dict["pending_safety_checks"] = [
                            check.model_dump() if hasattr(check, "model_dump") else check
                            for check in item.pending_safety_checks
                        ]
                    tool_calls.append(ToolCall.model_validate(call_dict))
                case "shell_call":
                    tool_calls.append(
                        ToolCall(
                            name="shell",
                            arguments=item.action.to_dict(),
                            id=item.call_id,
                        )
                    )
                case _:
                    continue

        usage: Usage | None = None
        if response.usage is not None:
            usage = Usage(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                cached_tokens=response.usage.input_tokens_details.cached_tokens,
            )
        # The Responses API has no finish_reason; truncation surfaces as
        # incomplete_details.reason ("max_output_tokens" / "content_filter").
        incomplete = response.incomplete_details
        return AgentStep(
            content="".join(text_chunks),
            reasoning="\n".join(reasoning_chunks) if reasoning_chunks else None,
            citations=citations,
            tool_calls=tool_calls,
            done=not tool_calls,
            finish_reason=incomplete.reason if incomplete is not None else None,
            model=response.model,
            usage=usage,
        )
