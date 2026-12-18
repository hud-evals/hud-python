"""What the provider agents' shared tool loop decides: that a call cut off mid-arguments
is refused, how long a tool may take, when a lost workspace ends the run, that
colliding MCP tool names fail it, and that a clip reaches the model but not the trace.

The loop is one implementation every provider agent runs, so each rule is checked on
one agent; what each provider does differently is ``test_provider_agents``."""

from __future__ import annotations

import asyncio
import base64
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest
from fastmcp import FastMCP
from fastmcp.tools import ToolResult as McpToolResult
from mcp.types import TextContent as McpTextContent

from hud.agents import ClaudeAgent, OpenAIChatAgent
from hud.agents.types import ClaudeConfig, OpenAIChatConfig, ToolStep
from hud.eval.file_tracking import ObservationBuffer, ObservedRecord
from hud.types import TextContent, VideoContent
from tests.fixtures.asgi import mcp_server
from tests.fixtures.environments import workspace_task
from tests.fixtures.models import Turn, call
from tests.fixtures.relay import relay

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Trace
    from tests.conftest import HudEnv
    from tests.fixtures.models import ModelRequest, Models
    from tests.fixtures.relay import FlakyRelay


def tool_results(trace: Trace) -> list[tuple[bool, str]]:
    """Each tool step on ``trace``, in order, as (whether it failed, its text)."""
    results = []
    for step in trace.steps:
        if isinstance(step, ToolStep):
            assert step.result is not None
            text = "".join(b.text for b in step.result.content if isinstance(b, TextContent))
            results.append((step.result.isError, text))
    return results


@pytest.fixture(autouse=True)
def signed_in(hud_env: HudEnv) -> None:
    hud_env.set(HUD_API_KEY="k")


async def test_a_call_cut_off_mid_arguments_is_refused_and_the_model_can_reissue_it(
    models: Models, tmp_path: Path
) -> None:
    root = tmp_path / "ws"
    cut_off = {
        "id": "call_cut",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "touch fi'},
    }
    models.script([Turn(native=(cut_off,)), call("bash", command="touch fixed"), Turn(text="done")])

    task = workspace_task(root)
    (trace,) = (await task().run(OpenAIChatAgent(OpenAIChatConfig(model="qwen3.6-plus")))).traces

    (cut_failed, _), (reissued_failed, _) = tool_results(trace)
    assert (trace.status, trace.stop_reason) == ("completed", "done")
    assert (cut_failed, reissued_failed, sorted(path.name for path in root.iterdir())) == (
        True,
        False,
        ["fixed"],
    )


async def test_a_claude_call_cut_off_by_max_tokens_is_refused_and_the_model_can_reissue_it(
    models: Models, tmp_path: Path
) -> None:
    root = tmp_path / "ws"
    cut_off = {
        "type": "tool_use",
        "id": "toolu_cut",
        "name": "bash",
        "input": '{"command": "touch cut", "restart": fa',
    }
    models.script(
        [
            Turn(native=(cut_off,), truncated=True),
            call("bash", command="touch fixed"),
            Turn(text="done"),
        ]
    )

    task = workspace_task(root)
    (trace,) = (await task().run(ClaudeAgent(ClaudeConfig(model="claude-sonnet-4-6")))).traces

    (cut_failed, _), (reissued_failed, _) = tool_results(trace)
    assert (trace.status, trace.stop_reason) == ("completed", "done")
    assert (cut_failed, reissued_failed, sorted(path.name for path in root.iterdir())) == (
        True,
        False,
        ["fixed"],
    )


@pytest.mark.parametrize(
    ("calls", "status"),
    [
        pytest.param(["shell", "shell", "shell"], "error", id="three-lost-calls-in-a-row"),
        pytest.param(
            ["shell", "ghost", "shell", "shell"], "completed", id="another-result-resets-the-count"
        ),
    ],
)
async def test_a_lost_workspace_ends_the_run_after_three_consecutive_failures(
    calls: list[str], status: str, models: Models, tmp_path: Path
) -> None:
    turns = [call("bash", command="true")] + [
        call("bash", command="true") if name == "shell" else call(name) for name in calls
    ]
    task = workspace_task(tmp_path / "ws")
    relays: list[FlakyRelay] = []

    async with AsyncExitStack() as stack:

        @task.env.initialize
        async def reach_the_workspace_through_a_relay() -> None:
            shell = task.env.capability("shell")
            address = urlsplit(shell.url)
            assert address.hostname is not None and address.port is not None
            workspace = await stack.enter_async_context(relay(address.hostname, address.port))
            relays.append(workspace)
            task.env.add_capability(replace(shell, url=f"ssh://127.0.0.1:{workspace.port}"))

        def answer(request: ModelRequest) -> Turn:
            if request.turn == 1:
                (workspace,) = relays
                workspace.refuse(sys.maxsize)
                workspace.sever()
            return turns[request.turn] if request.turn < len(turns) else Turn(text="done")

        models.respond(answer)
        (trace,) = (
            await task().run(OpenAIChatAgent(OpenAIChatConfig(model="qwen3.6-plus", max_steps=10)))
        ).traces

    assert trace.status == status
    if status == "error":
        assert trace.error == "SSH tool failure limit reached after 3 consecutive errors"


async def test_a_shell_call_past_the_tool_timeout_is_cut_off_and_the_run_goes_on(
    models: Models, tmp_path: Path
) -> None:
    root = tmp_path / "ws"
    models.script(
        [
            call("bash", command="sleep 3; touch late"),
            call("bash", command="touch quick"),
            Turn(text="done"),
        ]
    )

    task = workspace_task(root)
    (trace,) = (
        await task().run(
            OpenAIChatAgent(OpenAIChatConfig(model="qwen3.6-plus", tool_timeout_seconds=1))
        )
    ).traces
    await asyncio.sleep(3)

    (cut_failed, text), (quick_failed, _) = tool_results(trace)
    assert (trace.status, cut_failed, quick_failed) == ("completed", True, False)
    assert "timed out after 1s" in text
    assert ((root / "late").exists(), (root / "quick").exists()) == (False, True)


async def test_a_workspace_tool_blocked_on_its_file_is_cut_off_by_the_tool_timeout(
    models: Models, tmp_path: Path
) -> None:
    """Claude's editor reads the file itself, so a fifo blocks it rather than the shell."""
    root = tmp_path / "ws"
    root.mkdir()
    os.mkfifo(root / "pipe")
    edit = call(
        "str_replace_based_edit_tool",
        command="str_replace",
        path=f"{root}/pipe",
        old_str="a",
        new_str="b",
    )
    models.script([edit, Turn(text="done")])

    task = workspace_task(root)
    (trace,) = (
        await task().run(
            ClaudeAgent(ClaudeConfig(model="claude-sonnet-4-6", tool_timeout_seconds=1))
        )
    ).traces

    *_, (failed, text) = tool_results(trace)
    assert (trace.status, failed) == ("completed", True)
    assert "str_replace_based_edit_tool timed out after 1s" in text


def named(name: str, *tools: str) -> FastMCP:
    server = FastMCP(name)
    for tool in tools:
        server.tool(name=tool, description=f"Run {tool}.")(lambda: tool)
    return server


async def test_two_mcp_tools_qualified_to_one_name_fail_the_run(
    models: Models, tmp_path: Path
) -> None:
    models.script([Turn(text="done")])

    async with (
        mcp_server(named("a", "b__c"), name="a") as first,
        mcp_server(named("a__b", "c"), name="a__b") as second,
    ):
        task = workspace_task(tmp_path / "ws", capabilities=(first, second))
        (trace,) = (
            await task().run(OpenAIChatAgent(OpenAIChatConfig(model="qwen3.6-plus")))
        ).traces

    assert trace.error == (
        "[agent loop] ValueError: MCP tool name collision after qualification: 'a__b__c'"
    )
    assert models.requests() == []


class OneFragment(ObservationBuffer):
    def __init__(self) -> None:
        super().__init__()
        for index, data, t0, t1 in ((0, b"init", 0, 0), (1, b"frag", 0, 200_000)):
            segment = {"type": "video", "data": base64.b64encode(data).decode()}
            self.add(
                ObservedRecord(
                    "step.video_segment",
                    {"camera": "front", "index": index, "t0": t0, "t1": t1, "segment": segment},
                )
            )


async def test_a_clip_reaches_the_model_and_the_tool_step_keeps_only_its_stamp(
    models: Models, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hud.eval.run.ObservationBuffer", OneFragment)
    stamp = {"camera": "front", "t0": 0, "t1": 100_000, "fps": 10}
    server = FastMCP("robot")
    server.tool(name="move", description="Move.")(
        lambda: McpToolResult(
            content=[McpTextContent(type="text", text="moved")], meta={"hud/video": stamp}
        )
    )
    models.script([call("move"), Turn(text="done")])

    async with mcp_server(server, name="robot") as robot:
        task = workspace_task(tmp_path / "ws", capabilities=(robot,))
        (trace,) = (
            await task().run(
                OpenAIChatAgent(OpenAIChatConfig(model="qwen3.6-plus", video_clips=True))
            )
        ).traces

    sent = models.requests()[1].body["messages"][-1]["content"][-1]
    assert (
        sent["video_url"]["url"]
        == f"data:video/mp4;base64,{base64.b64encode(b'initfrag').decode()}"
    )
    (step,) = [s for s in trace.steps if isinstance(s, ToolStep)]
    assert step.result is not None
    (clip,) = [b for b in step.result.content if isinstance(b, VideoContent)]
    assert clip.model_dump(mode="json") == {
        "_meta": {"hud/video": stamp},
        "type": "video",
        "mimeType": "video/mp4",
    }
