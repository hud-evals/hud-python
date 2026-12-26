import contextlib
from datetime import UTC, datetime
from typing import Annotated, cast

import asyncssh
from pydantic import Field

from hud.agents.types import NoSettings, ToolStep
from hud.capabilities import MCP, SSH, Command, MCPCall, MCPClient, SSHClient
from hud.types import Solution, TextContent, ToolCall, ToolResult
from hud.types.agent import Agent, Run
from hud.utils.process import resolve_env_templates

OUTPUT_TAIL_CHARS = 2000


class OracleAgent(Agent[NoSettings]):
    """Carries out the task's reference solution and submits its answer."""

    name = "oracle"

    async def __call__(
        self,
        run: Run,
        solution: Solution[Annotated[Command | MCPCall, Field(discriminator="protocol")]],
        shells: list[SSH],
        tools: list[MCP],
    ) -> None:
        used = {action.capability for action in solution.actions}
        envs = [
            resolve_env_templates(action.env) if isinstance(action, Command) else {}
            for action in solution.actions
        ]
        async with contextlib.AsyncExitStack() as opened:
            ssh: dict[str | None, SSHClient] = {
                s.name: await opened.enter_async_context(s.open()) for s in shells if s.name in used
            }
            mcp: dict[str | None, MCPClient] = {
                t.name: await opened.enter_async_context(t.open()) for t in tools if t.name in used
            }
            for index, (action, env) in enumerate(zip(solution.actions, envs, strict=True), 1):
                started_at = datetime.now(UTC)
                match action:
                    case Command():
                        call = ToolCall(
                            name="ssh",
                            arguments={
                                "files": [file.path for file in action.files],
                                "command": action.command,
                                "env": dict(action.env),
                            },
                        )
                        shell = ssh[action.capability]
                        for file in action.files:
                            try:
                                await shell.write_bytes(
                                    file.path, file.content, executable=file.executable
                                )
                            except asyncssh.ProcessError as exc:
                                reason = cast("bytes", exc.stderr).decode(errors="replace")
                                raise RuntimeError(
                                    f"solution action {index}: the agent's user cannot write "
                                    f"{file.path!r}: {reason.strip()}"
                                ) from exc
                        script = shell.command(action.command, env)
                        done = await shell.run(script, encoding=None, stdin=asyncssh.DEVNULL)
                        stdout, stderr = (
                            cast("bytes", output).decode(errors="replace")
                            for output in (done.stdout, done.stderr)
                        )
                        result = ToolResult(
                            content=[TextContent(text=stdout + stderr)],
                            structured_content={
                                "exit_code": done.returncode,
                                "stdout": stdout,
                                "stderr": stderr,
                            },
                            is_error=done.returncode != 0,
                        )
                    case MCPCall():
                        call = action
                        result = await mcp[action.capability].call_tool(
                            action.name, action.arguments
                        )
                run.record(ToolStep(call=call, result=result, started_at=started_at))
                if result.is_error:
                    text = "".join(b.text for b in result.content if isinstance(b, TextContent))
                    raise RuntimeError(
                        f"solution action {index} ({call.name}) failed: {text[-OUTPUT_TAIL_CHARS:]}"
                    )
        run.trace.content = solution.answer
