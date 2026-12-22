from __future__ import annotations

import base64
import posixpath
import shlex
from typing import TYPE_CHECKING, Literal, cast

from hud.agents.base import Agent
from hud.agents.cli import WINDOWS_SHELLS
from hud.agents.types import OracleConfig, ToolStep
from hud.eval.solution import SOLUTION_ROOT, Solution, SolutionFile, SSHStep
from hud.types import TextContent, ToolCall, ToolResult
from hud.utils.env_templates import resolve_env_templates
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from hud.capabilities.base import CapabilityClient
    from hud.capabilities.mcp import MCPClient
    from hud.capabilities.ssh import SSHClient
    from hud.eval.run import Run

OUTPUT_TAIL_CHARS = 2000


class OracleAgent(Agent[OracleConfig]):
    """Runs a task's reference solution through its capabilities and submits its answer."""

    config_cls = OracleConfig

    async def __call__(self, run: Run, solution: Solution) -> None:
        kinds = {step.kind for step in solution.steps}
        ssh = cast("SSHClient", await _open(run, "ssh")) if "ssh" in kinds else None
        mcp = cast("MCPClient", await _open(run, "mcp")) if "mcp" in kinds else None
        if ssh is not None and ssh.capability.params.get("shell", "bash") in WINDOWS_SHELLS:
            raise ValueError(
                f"the solution's ssh steps run in a POSIX shell; capability "
                f"{ssh.capability.name!r} is a Windows shell"
            )
        if (
            ssh is not None
            and ssh.capability.params.get("isolation") == "none"
            and any(isinstance(step, SSHStep) and step.files for step in solution.steps)
        ):
            raise ValueError(
                f"the solution stages files under {SOLUTION_ROOT!r}, outside the workspace, but "
                f"capability {ssh.capability.name!r} is an unsandboxed workspace (isolation "
                "none), so staging would write to the host and share that directory across "
                "runs; run the environment where bubblewrap can sandbox its workspace"
            )
        for index, step in enumerate(solution.steps, start=1):
            started_at = now_iso()
            if isinstance(step, SSHStep):
                assert ssh is not None
                result = await _run_ssh(ssh, step)
                call = ToolCall(
                    name="ssh",
                    arguments={
                        "command": step.command,
                        "env": step.env,
                        "files": [file.path for file in step.files],
                    },
                )
                capability = ssh.capability.name
            else:
                assert mcp is not None
                result = await mcp.call_tool(step.tool, step.arguments)
                call = ToolCall(name=step.tool, arguments=step.arguments)
                capability = mcp.capability.name
            run.record(ToolStep(call=call, result=result, started_at=started_at))
            if result.isError:
                exit_code = (result.structuredContent or {}).get("exit_code")
                outcome = "failed" if exit_code is None else f"exited with {exit_code}"
                raise RuntimeError(
                    f"solution step {index} ({step.kind} on {capability!r}) {outcome}: "
                    f"{_text(result)[-OUTPUT_TAIL_CHARS:]}"
                )
        run.trace.content = solution.answer


async def _open(run: Run, protocol: Literal["ssh", "mcp"]) -> CapabilityClient:
    manifest = run.client.manifest
    assert manifest is not None
    published = [
        capability
        for capability in manifest.bindings
        if capability.protocol.partition("/")[0] == protocol
    ]
    if len(published) != 1:
        names = ", ".join(capability.name for capability in published) or "none"
        raise ValueError(
            f"the solution's {protocol} steps need exactly one {protocol} capability; "
            f"the environment publishes {names}"
        )
    return await run.client.open(published[0].name)


async def _run_ssh(ssh: SSHClient, step: SSHStep) -> ToolResult:
    if step.files:
        await _stage(ssh, step.files)
    if step.command is None:
        staged = f"staged {len(step.files)} file(s) under {SOLUTION_ROOT}"
        return ToolResult(content=[TextContent(type="text", text=staged)])
    exports = "".join(
        f"export {key}={shlex.quote(value)}\n"
        for key, value in resolve_env_templates(step.env).items()
    )
    result = await ssh.run(exports + step.command, check=False, encoding=None)
    stdout, stderr = _decode(result.stdout), _decode(result.stderr)
    return ToolResult(
        content=[TextContent(type="text", text=stdout + stderr)],
        structuredContent={"exit_code": result.returncode, "stdout": stdout, "stderr": stderr},
        isError=result.returncode != 0,
    )


async def _stage(ssh: SSHClient, files: list[SolutionFile]) -> None:
    created = await ssh.run(f"mkdir -p {shlex.quote(SOLUTION_ROOT)}", check=False, encoding=None)
    if created.returncode != 0:
        raise RuntimeError(
            f"the agent user cannot create {SOLUTION_ROOT!r} to stage solution files; serve the "
            "environment with a hud release whose workspaces create it for the oracle, or let "
            f"the agent user create it: {_decode(created.stderr).strip()}"
        )
    for file in files:
        path = posixpath.join(SOLUTION_ROOT, file.path)
        target = shlex.quote(path)
        write = f"base64 -d > {target}" if file.data else f": > {target}"
        command = f"mkdir -p {shlex.quote(posixpath.dirname(path))} && {write}"
        if file.executable:
            command += f" && chmod +x {target}"
        stdin = {"input": base64.b64encode(file.data).decode("ascii")} if file.data else {}
        staged = await ssh.run(command, check=False, **stdin)
        if staged.returncode != 0:
            raise RuntimeError(
                f"staging solution file {file.path!r} under {SOLUTION_ROOT!r} failed: "
                f"{_decode(staged.stderr).strip()}"
            )


def _text(result: ToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


def _decode(value: bytes | str | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value or ""
