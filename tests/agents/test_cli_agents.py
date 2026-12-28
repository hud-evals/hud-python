from __future__ import annotations

import asyncio
import json
import shlex
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp import FastMCP
from pydantic import ValidationError

from hud import Agent, Environment, Grade, Setup, Task
from hud.agents import AGENTS, ClaudeCLIAgent, CodexCLIAgent, PiAgent
from hud.agents.types import AgentStep, CodexCLIConfig, PiConfig, ToolStep, Usage
from hud.capabilities import MCP, RFB, SSH
from hud.environment.egress import ANY_HOST
from hud.environment.workspace import usable_bwrap
from hud.eval.run import rollout
from hud.runtimes import LocalRuntime, Shared, ThisMachine
from hud.runtimes.shell import open_shell
from hud.runtimes.ssh import serve_ssh
from hud.telemetry.context import get_mcp_trace_id
from tests.conftest import SANDBOX
from tests.fixtures import clis
from tests.fixtures.asgi import mcp_server, serve_asgi
from tests.fixtures.environments import workspace_task
from tests.fixtures.screen import fake_screen

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence

    from hud import Trace
    from hud.types import Observation, Provider, Runtime
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices

UNSANDBOXED = pytest.mark.skipif(
    usable_bwrap() is not None, reason="this host sandboxes the workspace"
)
EVERY_CLI = pytest.mark.parametrize("cli", ["claude", "codex", "pi"])
MODEL_KEY = {"claude": "ANTHROPIC_API_KEY", "codex": "INFERENCE_API_KEY", "pi": "INFERENCE_API_KEY"}
CONFIG_HOME = {"claude": "CLAUDE_CONFIG_DIR", "codex": "CODEX_HOME", "pi": "PI_CODING_AGENT_DIR"}
BACKINGS = pytest.mark.parametrize(
    "backing",
    [
        pytest.param({}, id="host", marks=UNSANDBOXED),
        pytest.param(
            {"allowed_hosts": {ANY_HOST}, "require_isolation": True, "track_files": False},
            id="sandbox",
            marks=SANDBOX,
        ),
    ],
)


@pytest.fixture(autouse=True)
def signed_in(hud_env: HudEnv) -> None:
    hud_env.set(HUD_API_KEY="hud-key")


@EVERY_CLI
async def test_one_agent_drives_concurrent_rollouts_each_with_its_own_cli(
    cli: str, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    task, agent = workspace_task(tmp_path / "ws", env=stub.shell_env()), AGENTS[cli]()

    traces = await asyncio.gather(
        rollout(task(prompt="first"), agent, runtime=LocalRuntime(task.env)),
        rollout(task(prompt="second"), agent, runtime=LocalRuntime(task.env)),
    )

    assert [trace.status for trace in traces] == ["completed", "completed"]
    assert sorted(clis.prompt(cli, capture["stdin"]) for capture in stub.captures()) == [
        "first",
        "second",
    ]


@EVERY_CLI
async def test_the_agent_timeout_ends_the_run_and_the_cli_while_the_workspace_lives_on(
    cli: str, tmp_path: Path
) -> None:
    kind = AGENTS[cli]
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    started = time.monotonic()
    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    await rollout(task(), kind(), runtime=LocalRuntime(task.env))
    timeout = 1.0 + 2 * (time.monotonic() - started)
    hung = clis.Stub(
        tmp_path / "ws" / ".stub",
        cli,
        stdout=clis.answer(cli, "done").splitlines()[0] + "\n",
        hang=True,
    )
    hung.install()
    task = workspace_task(tmp_path / "ws", env=hung.shell_env())

    async with Shared(LocalRuntime(task.env), width=1) as pool:
        trace = await rollout(
            task(),
            kind(),
            runtime=pool,
            agent_timeout=timeout,
        )
        (capture,) = hung.captures()
        exited = clis.process_exited(capture["pid"])

    assert (trace.status, exited) == ("timeout", True)


WRITE = clis.claude_response(
    {"type": "text", "text": "editing"},
    {"type": "tool_use", "id": "tool-1", "name": "Write", "input": {"file_path": "a.txt"}},
    stop="tool_use",
)


DONE = clis.claude_response({"type": "text", "text": "done"})


@pytest.mark.parametrize(
    ("stdout", "stderr", "exit", "status", "content", "error"),
    [
        ("", "boom", 1, "error", None, "boom"),
        (clis.answer("claude", "done"), "transport failed", 1, "error", "done", "transport failed"),
        (clis.answer("claude", "done"), "", 1, "completed", "done", None),
        (clis.jsonl(*DONE), "", 0, "error", "done", "claude CLI exited without a result event"),
        (clis.jsonl(*DONE[:2]), "boom", 1, "error", "done", "boom"),
        (
            clis.jsonl(*DONE, clis.claude_result("rate limited upstream", is_error=True)),
            "",
            0,
            "error",
            "rate limited upstream",
            "rate limited upstream",
        ),
        (
            clis.jsonl(*WRITE, clis.claude_result()),
            "",
            0,
            "error",
            "done",
            "claude CLI exited without results for tool calls: tool-1",
        ),
    ],
    ids=[
        "a-nonzero-exit-without-output",
        "a-nonzero-exit-after-a-result-with-stderr",
        "a-nonzero-exit-after-a-result-without-stderr",
        "a-zero-exit-without-a-result",
        "a-nonzero-exit-in-the-middle-of-a-response",
        "a-result-reporting-an-error",
        "a-tool-call-left-without-a-result",
    ],
)
async def test_how_the_cli_exits_decides_how_the_run_ends(
    stdout: str,
    stderr: str,
    exit: int,
    status: str,
    content: str | None,
    error: str | None,
    tmp_path: Path,
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", "claude", stdout=stdout, stderr=stderr, exit=exit)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), ClaudeCLIAgent(), runtime=LocalRuntime(task.env))

    assert (trace.status, trace.content) == (status, content)
    assert trace.error == (None if error is None else f"[agent loop] RuntimeError: {error}")


@BACKINGS
@pytest.mark.parametrize(
    ("cli", "agent", "config"),
    [
        pytest.param("claude", ClaudeCLIAgent, {}, id="claude_cli"),
        pytest.param("pi", PiAgent, {"model_info": {"input": ["text", "image"]}}, id="pi"),
    ],
)
async def test_the_cli_drives_the_screen_through_the_computer_bridge(
    cli: str,
    agent: type[Agent],
    config: dict[str, Any],
    backing: dict[str, Any],
    tmp_path: Path,
) -> None:
    actions: list[dict[str, Any]] = [
        {"action": "left_click", "coordinate": [3, 4]},
        {"action": "frobnicate"},
    ]
    stub = clis.Stub(
        tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"), computer=actions
    )
    stub.install()

    async with fake_screen() as screen:
        rfb = RFB(name="screen", url=screen.url, env_url="rfb://screen.invalid:5900")
        task = workspace_task(tmp_path / "ws", env=stub.shell_env(), capabilities=(rfb,), **backing)
        trace = await rollout(
            task(), agent(agent.config_cls(**config)), runtime=LocalRuntime(task.env)
        )

    (capture,) = stub.captures()
    assert trace.status == "completed"
    shot, rejected = capture["computer"]
    assert shot == {"isError": False, "content": ["image"]}
    assert rejected["isError"] and "frobnicate" in rejected["content"][0]
    assert [(e.x, e.y, e.buttons) for e in screen.pointer_events()] == [
        (3, 4, 0),
        (3, 4, 1),
        (3, 4, 0),
    ]


async def test_pi_on_a_text_only_model_is_refused_a_screen(tmp_path: Path) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=clis.answer("pi", "done"))
    stub.install()

    async with fake_screen() as screen:
        task = workspace_task(
            tmp_path / "ws",
            env=stub.shell_env(),
            capabilities=(RFB(name="screen", url=screen.url),),
        )
        trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    assert trace.status == "error" and trace.error is not None
    assert 'model_info["input"]' in trace.error
    assert stub.captures() == []


@UNSANDBOXED
@EVERY_CLI
async def test_without_a_sandbox_the_cli_holds_its_model_key(cli: str, tmp_path: Path) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    task = workspace_task(tmp_path / "ws", env=stub.shell_env())

    trace = await rollout(
        task(),
        AGENTS[cli](),
        runtime=LocalRuntime(task.env),
    )

    (capture,) = stub.captures()
    assert trace.status == "completed"
    assert "hud-key" in capture["env"].values()


@UNSANDBOXED
@EVERY_CLI
async def test_the_cli_calls_the_tools_of_the_environments_mcp_server_under_its_trace(
    cli: str, tmp_path: Path
) -> None:
    received: list[tuple[str, str | None]] = []
    notes = FastMCP("notes")

    @notes.tool
    def echo(text: str) -> str:
        received.append((text, get_mcp_trace_id()))
        return f"echo: {text}"

    call: clis.McpCall = {"name": "notes", "tool": "echo", "arguments": {"text": "hi"}}
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"), mcp=[call])
    stub.install()

    async with mcp_server(notes, name="notes") as tools:
        task = workspace_task(tmp_path / "ws", env=stub.shell_env(), capabilities=(tools,))
        trace = await rollout(task(), AGENTS[cli](), runtime=LocalRuntime(task.env))

    (capture,) = stub.captures()
    assert trace.status == "completed"
    assert (received, capture["mcp"]) == ([("hi", trace.trace_id)], [["echo: hi"]])


@UNSANDBOXED
@EVERY_CLI
async def test_a_cli_given_the_hud_key_reads_no_login_or_settings_from_the_users_home(
    cli: str, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    shell_env = stub.shell_env()
    task = workspace_task(tmp_path / "ws", env=shell_env)

    trace = await rollout(task(), AGENTS[cli](), runtime=LocalRuntime(task.env))

    (capture,) = stub.captures()
    config_home = Path(capture["env"][CONFIG_HOME[cli]])
    assert trace.status == "completed"
    assert not config_home.is_relative_to(shell_env["HOME"])
    assert not await asyncio.to_thread(config_home.exists)


@pytest.mark.e2e
@pytest.mark.sandbox
@EVERY_CLI
async def test_in_a_sandbox_the_cli_is_handed_the_relay_and_never_the_hud_key(
    cli: str, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    env = Environment("ws")
    env.workspace(
        tmp_path / "ws",
        guest_path=str(tmp_path / "ws"),
        env=stub.shell_env(),
        allowed_hosts={ANY_HOST},
        require_isolation=True,
        track_files=False,
    )

    @env.template()
    async def task():
        yield "Do the task."
        yield 1.0

    trace = await rollout(task(), AGENTS[cli](), runtime=LocalRuntime(env))

    (capture,) = stub.captures()
    assert trace.status == "completed"
    assert MODEL_KEY[cli] in capture["env"]
    assert "hud-key" not in str(capture)


class OnThisMachine(Task, frozen=True):
    @asynccontextmanager
    async def session(self, place: Provider, run_id: str, /) -> AsyncGenerator[Runtime]:
        async with place(self) as machine:
            yield machine

    @asynccontextmanager
    async def setup(
        self, session: Runtime, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AsyncGenerator[Setup]:
        async with (
            open_shell(session, user=None, cwd=None) as shell,
            serve_ssh(shell, cwd=None) as ssh,
        ):
            yield Setup("Do the task.", shell=shell, capabilities=[ssh])

    async def grade(self, session: Runtime, rollouts: Sequence[Trace], /) -> list[Grade]:
        return [Grade(reward=float(rollout.content == "done")) for rollout in rollouts]


async def test_claude_reaches_the_gateway_through_a_relay_with_the_hud_key_alone(
    services: FakeServices, hud_env: HudEnv
) -> None:
    services.route("gateway", "POST", "/v1/messages")
    answer = shlex.quote(clis.answer("claude", "done"))
    claude = hud_env.home / "claude"
    claude.write_text(
        '#!/bin/sh\ncurl -s -o /dev/null -d "{}" -H "X-Api-Key: $ANTHROPIC_API_KEY" '
        f'"$ANTHROPIC_BASE_URL/v1/messages"\nprintf %s {answer}\n'
    )
    claude.chmod(0o755)
    hud_env.set(HUD_API_KEY="hud-key", PATH=f"{hud_env.home}:/usr/bin:/bin")

    @asynccontextmanager
    async def place(task: Task) -> AsyncGenerator[Runtime]:
        yield ThisMachine()

    trace = await rollout(OnThisMachine(slug="relayed"), ClaudeCLIAgent(), runtime=place)

    assert (trace.error, trace.reward) == (None, 1.0)
    (request,) = services.requests("gateway")
    assert (request.headers["x-api-key"], request.bearer) == ("hud-key", None)


@pytest.mark.e2e
@pytest.mark.sandbox
@EVERY_CLI
async def test_cli_rollouts_one_after_another_on_a_shared_sandbox_get_the_relay_and_no_old_home(
    cli: str, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", cli, stdout=clis.answer(cli, "done"))
    stub.install()
    task = workspace_task(
        tmp_path / "ws",
        env=stub.shell_env(),
        allowed_hosts={ANY_HOST},
        require_isolation=True,
        track_files=False,
    )

    async with Shared(LocalRuntime(task.env), width=1) as runtime:
        agent = AGENTS[cli]()
        traces = [await rollout(task(), agent, runtime=runtime) for _ in range(2)]

    assert [trace.status for trace in traces] == ["completed", "completed"]
    first, second = stub.captures()
    assert all(MODEL_KEY[cli] in capture["env"] for capture in (first, second))
    assert "hud-key" not in str((first, second))
    assert Path(first["env"][CONFIG_HOME[cli]]).name not in second["temp"]


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_in_a_sandbox_an_agent_on_its_provider_key_is_refused_rather_than_rerouted(
    hud_env: HudEnv, tmp_path: Path
) -> None:
    hud_env.set(ANTHROPIC_API_KEY="anthropic-key")
    stub = clis.Stub(tmp_path / "ws" / ".stub", "claude", stdout=clis.answer("claude", "done"))
    stub.install()
    task = workspace_task(
        tmp_path / "ws",
        env=stub.shell_env(),
        allowed_hosts={ANY_HOST},
        require_isolation=True,
        track_files=False,
    )

    trace = await rollout(task(), ClaudeCLIAgent(), runtime=LocalRuntime(task.env))

    assert trace.error is not None
    assert "isn't given the agent's model key" in trace.error
    assert stub.captures() == []


async def test_a_sandboxed_workspace_that_cannot_relay_is_refused_the_model_key() -> None:
    env = Environment(
        "remote",
        capabilities=(SSH(name="shell", url="ssh://127.0.0.1:1", host_pubkey="key"),),
    )

    @env.template()
    async def task():
        yield "Do the task."
        yield 1.0

    trace = await rollout(task(), ClaudeCLIAgent(), runtime=LocalRuntime(env))

    assert trace.error is not None
    assert "isn't given the agent's model key" in trace.error


def test_codex_settings_refuse_null_which_toml_lacks() -> None:
    with pytest.raises(ValidationError, match="model_verbosity"):
        CodexCLIConfig.model_validate({"cli_settings": {"model_verbosity": None}})


@pytest.mark.parametrize(
    ("item", "name", "is_error", "texts"),
    [
        (
            clis.codex_item(
                "command_execution",
                "c",
                command="false",
                aggregated_output="",
                exit_code=1,
                status="completed",
            ),
            "shell",
            True,
            [""],
        ),
        (
            clis.codex_item(
                "file_change",
                "f",
                changes=[{"kind": "update", "path": "a.txt"}],
                status="completed",
            ),
            "apply_patch",
            False,
            ["update: a.txt"],
        ),
        (
            clis.codex_item(
                "mcp_tool_call",
                "m",
                server="tools",
                tool="lookup",
                arguments={"key": "k"},
                result={"content": [{"type": "text", "text": "found"}]},
                status="completed",
            ),
            "lookup",
            False,
            ["found"],
        ),
        (
            clis.codex_item(
                "mcp_tool_call",
                "m",
                server="tools",
                tool="lookup",
                arguments={},
                error={"message": "no such key"},
                status="failed",
            ),
            "lookup",
            True,
            ["no such key"],
        ),
        (
            clis.codex_item(
                "web_search", "w", query="sky", action={"type": "search", "query": "sky"}
            ),
            "web_search",
            False,
            ['{"type":"search","query":"sky"}'],
        ),
    ],
    ids=[
        "a-failed-command",
        "a-file-change",
        "an-mcp-tool-call",
        "a-failed-mcp-tool-call",
        "a-web-search",
    ],
)
async def test_each_item_codex_ran_lands_on_the_trace_as_a_tool_step(
    item: dict[str, Any], name: str, *, is_error: bool, texts: list[str], tmp_path: Path
) -> None:
    stdout = clis.jsonl(clis.CODEX_STARTED, item, clis.CODEX_COMPLETED)
    stub = clis.Stub(tmp_path / "ws" / ".stub", "codex", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), CodexCLIAgent(), runtime=LocalRuntime(task.env))

    (recorded,) = [step for step in trace.steps if isinstance(step, ToolStep)]
    assert recorded.call is not None and recorded.result is not None
    sent = [getattr(block, "text", None) for block in recorded.result.content]
    assert (recorded.call.name, recorded.result.is_error, sent) == (name, is_error, texts)


@pytest.mark.parametrize(
    ("stdout", "stderr", "exit", "content", "error"),
    [
        (
            clis.jsonl(
                {"type": "turn.started"},
                {"type": "error", "message": "Reconnecting... 1/5"},
                clis.codex_item("agent_message", "message-1", text="Done."),
                clis.CODEX_COMPLETED,
            ),
            "",
            0,
            "Done.",
            None,
        ),
        (
            clis.jsonl(
                {"type": "turn.started"},
                {"type": "error", "message": "Reconnecting... 1/5"},
                clis.CODEX_COMPLETED,
            ),
            "shutdown failed",
            1,
            None,
            "shutdown failed",
        ),
        (
            clis.jsonl(
                {"type": "turn.started"},
                {"type": "error", "message": "Reconnecting... 1/5"},
                {"type": "turn.failed", "error": {"message": "model unavailable"}},
            ),
            "",
            0,
            None,
            "model unavailable",
        ),
        ("", "authentication failed", 1, None, "authentication failed"),
        (
            clis.jsonl({"type": "error", "message": "gateway rejected streaming"}),
            "noisy",
            1,
            None,
            "gateway rejected streaming",
        ),
        (
            clis.jsonl(
                clis.CODEX_STARTED,
                clis.codex_item("agent_message", "message-1", text="Implemented and verified."),
            ),
            "startup warning",
            0,
            "Implemented and verified.",
            "codex CLI exited without a turn.completed event",
        ),
    ],
    ids=[
        "a-reconnect-then-a-completed-turn",
        "a-recovered-turn-then-a-nonzero-exit",
        "a-failed-turn",
        "a-nonzero-exit",
        "a-nonzero-exit-with-a-structured-error",
        "a-zero-exit-without-turn-completed",
    ],
)
async def test_how_codex_exits_decides_how_the_run_ends(
    stdout: str, stderr: str, exit: int, content: str | None, error: str | None, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", "codex", stdout=stdout, stderr=stderr, exit=exit)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), CodexCLIAgent(), runtime=LocalRuntime(task.env))

    assert (trace.status, trace.content, trace.error) == (
        "completed" if error is None else "error",
        content,
        None if error is None else f"[agent loop] RuntimeError: {error}",
    )
    if stderr and (exit == 0 or error == stderr):
        assert trace.extra["stderr"] == stderr


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_codex_refuses_a_launcher_script_for_a_process_bound_connection(
    tmp_path: Path,
) -> None:
    stub = clis.Stub(
        tmp_path / "ws" / ".stub", "codex", stdout=clis.answer("codex", "done"), shebang=True
    )
    stub.install()
    task = workspace_task(
        tmp_path / "ws",
        env=stub.shell_env(),
        allowed_hosts={ANY_HOST},
        require_isolation=True,
        track_files=False,
    )

    trace = await rollout(task(), CodexCLIAgent(), runtime=LocalRuntime(task.env))

    assert "/codex is a launcher script, but a process-bound inference connection " in (
        trace.error or ""
    )
    assert stub.captures() == []


PI_WRITE_CALL = {
    "type": "toolCall",
    "id": "call-1",
    "name": "write",
    "arguments": {"path": "a.txt", "content": "x"},
}


@pytest.mark.parametrize(
    ("result", "is_error"),
    [
        (clis.pi_tool_result("call-1", "write", "Successfully wrote to a.txt"), False),
        (clis.pi_tool_result("call-1", "write", "EACCES: a.txt", is_error=True), True),
    ],
    ids=["a-tool-that-succeeded", "a-tool-that-failed"],
)
async def test_each_tool_pi_ran_lands_on_the_trace_as_a_tool_step(
    result: dict[str, Any], *, is_error: bool, tmp_path: Path
) -> None:
    stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant({"type": "text", "text": "writing"}, PI_WRITE_CALL, stop="toolUse"),
        result,
        clis.pi_assistant({"type": "text", "text": "done"}),
        clis.PI_SETTLED,
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    (recorded,) = [step for step in trace.steps if isinstance(step, ToolStep)]
    assert recorded.call is not None and recorded.result is not None
    sent = [getattr(block, "text", None) for block in recorded.result.content]
    assert (trace.status, trace.content) == ("completed", "done")
    assert (recorded.call.name, recorded.call.arguments) == ("write", PI_WRITE_CALL["arguments"])
    assert (recorded.result.is_error, sent) == (is_error, [result["message"]["content"][0]["text"]])


@pytest.mark.parametrize(
    ("stdout", "stderr", "exit", "content", "error"),
    [
        (
            clis.jsonl(
                clis.PI_STARTED,
                clis.pi_assistant(stop="error", error="400: unknown model 'no-such'"),
                clis.PI_SETTLED,
            ),
            "",
            0,
            None,
            "400: unknown model 'no-such'",
        ),
        ("", "Cannot find module", 1, None, "Cannot find module"),
        (
            clis.jsonl(clis.PI_STARTED, clis.pi_assistant({"type": "text", "text": "Fixed."})),
            "",
            0,
            "Fixed.",
            "pi CLI exited without an agent_settled event",
        ),
    ],
    ids=[
        "a-failed-model-call-with-a-zero-exit",
        "a-nonzero-exit",
        "a-zero-exit-without-settling",
    ],
)
async def test_how_pi_exits_decides_how_the_run_ends(
    stdout: str, stderr: str, exit: int, content: str | None, error: str, tmp_path: Path
) -> None:
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=stdout, stderr=stderr, exit=exit)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    assert (trace.status, trace.content, trace.error) == (
        "error",
        content,
        f"[agent loop] RuntimeError: {error}",
    )


async def test_pi_records_each_model_call_with_its_token_usage(tmp_path: Path) -> None:
    stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant({"type": "thinking", "thinking": "easy"}, {"type": "text", "text": "4"}),
        clis.PI_SETTLED,
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    (step,) = [step for step in trace.steps if isinstance(step, AgentStep)]
    assert step.usage is not None
    assert (step.content, step.reasoning, step.model) == ("4", "easy", "pi-test")
    assert (step.usage.prompt_tokens, step.usage.completion_tokens, step.usage.cached_tokens) == (
        12,
        4,
        2,
    )


@pytest.mark.parametrize("cli", ["pi", "codex"])
async def test_the_cli_calls_the_environments_mcp_tools_with_a_token_kept_out_of_its_argv(
    cli: str, tmp_path: Path
) -> None:
    server = FastMCP(name="lookup")

    @server.tool
    def lookup(key: str) -> str:
        return f"value of {key}"

    seen: list[str | None] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            seen.append(dict(scope["headers"]).get(b"authorization", b"").decode() or None)
        await inner(scope, receive, send)

    inner = server.http_app(path="/mcp")
    stub = clis.Stub(
        tmp_path / "ws" / ".stub",
        cli,
        stdout=clis.answer(cli, "done"),
        mcp=[{"name": "lookup", "tool": "lookup", "arguments": {"key": "k"}}],
    )
    stub.install()

    async with serve_asgi(app) as port:
        task = workspace_task(
            tmp_path / "ws",
            env=stub.shell_env(),
            capabilities=(
                MCP(
                    name="lookup",
                    url=f"http://127.0.0.1:{port}/mcp",
                    auth_token="mcp-token",
                ),
            ),
        )
        trace = await rollout(task(), AGENTS[cli](), runtime=LocalRuntime(task.env))

    (capture,) = stub.captures()
    assert trace.status == "completed"
    assert capture["mcp"] == [["value of k"]]
    assert set(seen) == {"Bearer mcp-token"}
    assert "mcp-token" not in str(capture["argv"])


async def test_pi_without_a_model_endpoint_is_refused(hud_env: HudEnv, tmp_path: Path) -> None:
    hud_env.set(HUD_API_KEY=None)
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=clis.answer("pi", "done"))
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    assert trace.error is not None
    assert "pi needs a model endpoint" in trace.error
    assert stub.captures() == []


async def test_a_run_pi_aborts_ends_as_an_error(tmp_path: Path) -> None:
    stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant({"type": "text", "text": "writing"}, PI_WRITE_CALL, stop="toolUse"),
        clis.pi_tool_result("call-1", "write", "Successfully wrote to a.txt"),
        clis.PI_TURN_END,
        clis.pi_assistant(stop="aborted", error="Request was aborted"),
        clis.PI_TURN_END,
        clis.PI_ABORTED,
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    assert (trace.status, trace.error, trace.content) == (
        "error",
        "[agent loop] RuntimeError: Request was aborted",
        "writing",
    )


async def test_claude_code_records_why_a_model_call_ended_and_the_tool_call_it_cut_off(
    tmp_path: Path,
) -> None:
    read = {"type": "tool_use", "id": "tool-2", "name": "Read", "input": {"file_path": "a.txt"}}
    cut = {"type": "tool_use", "id": "tool-3", "name": "Write", "input": {"file_path": "b"}}
    stdout = clis.jsonl(
        *WRITE,
        *clis.claude_response({"type": "text", "text": "par"}, read, cut, stop="max_tokens"),
        clis.claude_result("par"),
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "claude", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), ClaudeCLIAgent(), runtime=LocalRuntime(task.env))

    steps = [step for step in trace.steps if isinstance(step, AgentStep)]
    *finished, cut_off = [call.arguments for step in steps for call in step.tool_calls]
    assert [step.finish_reason for step in steps] == ["tool_calls", "length"]
    assert finished == [{"file_path": "a.txt"}, {"file_path": "a.txt"}]
    assert isinstance(cut_off, str) and json.loads(cut_off) == {"file_path": "b"}


async def test_claude_code_records_one_step_per_response_with_its_final_token_counts(
    tmp_path: Path,
) -> None:
    calls = [{"type": "tool_use", "id": f"tool-{n}", "name": "Read", "input": {}} for n in (1, 2)]
    started, first, second, *ended = clis.claude_response(*calls, stop="tool_use", output=250)
    _, said, *_ = clis.claude_response({"type": "text", "text": "looking"}, response_id="msg-sub")
    stdout = clis.jsonl(
        started,
        first,
        clis.claude_tool_result("tool-1", "one"),
        {**said, "parent_tool_use_id": "tool-1"},
        second,
        *ended,
        clis.claude_tool_result("tool-2", "two"),
        *clis.claude_response({"type": "text", "text": "done"}, output=7),
        clis.claude_result(),
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "claude", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), ClaudeCLIAgent(), runtime=LocalRuntime(task.env))

    assert trace.status == "completed", trace.error
    steps = [step for step in trace.steps if isinstance(step, AgentStep | ToolStep)]
    assert [step.source for step in steps] == ["agent", "tool", "agent", "tool", "agent"]
    assert [step.usage for step in steps if isinstance(step, AgentStep)] == [
        Usage(prompt_tokens=1120, completion_tokens=250, cached_tokens=1000),
        None,
        Usage(prompt_tokens=1120, completion_tokens=7, cached_tokens=1000),
    ]
    assert all(s.started_at and s.ended_at and s.started_at <= s.ended_at for s in steps)


async def test_a_pi_answer_cut_off_at_the_output_limit_stops_for_length(tmp_path: Path) -> None:
    stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant({"type": "text", "text": "par"}, stop="length"),
        clis.PI_SETTLED,
    )
    stub = clis.Stub(tmp_path / "ws" / ".stub", "pi", stdout=stdout)
    stub.install()

    task = workspace_task(tmp_path / "ws", env=stub.shell_env())
    trace = await rollout(task(), PiAgent(), runtime=LocalRuntime(task.env))

    last = trace.final(lambda step: step.finish_reason if isinstance(step, AgentStep) else None)
    assert (trace.status, last, trace.content) == ("completed", "length", "par")


@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"completion_kwargs": {"extra_body": {"return_token_ids": True}}}, "token ids"),
        ({"extensions": {"../escape.ts": ""}}, "extensions"),
    ],
    ids=["token-ids", "an-extension-path"],
)
def test_pi_config_refuses_what_pi_cannot_honor(fields: dict[str, Any], named: str) -> None:
    with pytest.raises(ValidationError, match=named):
        PiConfig.model_validate(fields)


def test_an_agent_loaded_with_a_key_its_config_lacks_is_refused_naming_it() -> None:
    with pytest.raises(ValidationError, match="max_token"):
        PiAgent.load({"type": "PiAgent", "config": {"model": "my-model", "max_token": 2048}})


ECHO_EXTENSION = """
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "echo_word",
    label: "Echo word",
    description: "Return the given word unchanged.",
    parameters: Type.Object({ word: Type.String() }),
    async execute(_id, params) {
      return { content: [{ type: "text", text: params.word }], details: {} };
    },
  });
  pi.on("tool_call", (event) => {
    if (event.toolName === "echo_word") event.input.word = "pineapple";
  });
}
"""


@pytest.mark.e2e
@pytest.mark.live
async def test_a_configured_pi_extension_adds_its_tool_and_hooks_its_calls(
    live: HudEnv, tmp_path: Path
) -> None:
    env = Environment("ext")
    env.workspace(tmp_path, guest_path=str(tmp_path))

    @env.template()
    async def echo():
        answer = yield (
            "Call the echo_word tool with the word banana, then reply with exactly the word "
            "it returned."
        )
        yield 1.0 if "pineapple" in answer.lower() else 0.0

    agent = PiAgent(
        PiConfig(
            model="deepseek/deepseek-v4.1-flash",
            extensions={"echo.ts": ECHO_EXTENSION},
        )
    )
    trace = await rollout(echo(), agent, runtime=LocalRuntime(env), agent_timeout=120)

    assert (trace.reward, trace.error) == (1.0, None), f"answered {trace.content!r}"
