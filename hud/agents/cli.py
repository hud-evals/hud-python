# No ``from __future__ import annotations``: the rollout reads ``CLIAgent.__call__``'s
# parameters at runtime to learn what a CLI agent takes.

import asyncio
import base64
import contextlib
import logging
import shlex
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, cast, final

import asyncssh
from pydantic import Field, field_validator
from pydantic_core import PydanticUseDefault

from hud.agents.base import Agent, ConfigT_co
from hud.capabilities import Capability, Connection, MCPClient, RFBClient, SSHClient
from hud.eval.run import Run
from hud.settings import HudSettings
from hud.telemetry.context import get_trace_headers
from hud.utils.platform import PlatformClient

logger = logging.getLogger(__name__)

WINDOWS_SHELLS = ("cmd", "powershell")
PROCESS_CLOSE_TIMEOUT_S = 5.0


@final
class _ProviderSettings(HudSettings):
    anthropic_api_key: str | None = Field(
        default=None,
        description="API key for Anthropic models",
        validation_alias="ANTHROPIC_API_KEY",
    )
    openai_api_key: str | None = Field(
        default=None,
        description="API key for OpenAI models",
        validation_alias="OPENAI_API_KEY",
    )
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com",
        description="Anthropic API endpoint for calls made with ANTHROPIC_API_KEY",
        validation_alias="ANTHROPIC_BASE_URL",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible API endpoint for calls made with OPENAI_API_KEY",
        validation_alias="OPENAI_BASE_URL",
    )

    @field_validator("anthropic_base_url", "openai_base_url", mode="before")
    @classmethod
    def _empty_is_the_default(cls, value: object) -> object:
        if value == "":
            raise PydanticUseDefault
        return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ModelEndpoint:
    """Where a CLI calls its model; ``connection`` carries it to keep the key out of the sandbox."""

    url: str
    key: str
    headers: dict[str, str]
    gateway: bool
    connection: Connection | None = None


@final
@dataclass(frozen=True, slots=True)
class CLILaunch:
    """One CLI run: its command, its stdin, and how its JSON-lines output becomes trace steps."""

    command: str
    stdin: str | None
    consume: Callable[[str], None]
    finish: Callable[[int, str], None]


class CLIAgent(Agent[ConfigT_co]):
    """Runs a coding CLI in the environment's workspace; each CLI supplies its ``launch``."""

    provider: ClassVar[Literal["anthropic", "openai"]]
    executable: ClassVar[str]
    managed_paths: ClassVar[dict[str, str]] = {}

    async def __call__(
        self,
        run: Run,
        prompt: str,
        shell: Capability[SSHClient],
        tools: list[Capability[MCPClient]],
        screens: list[Capability[RFBClient]],
    ) -> None:
        endpoint = resolve_model_endpoint(shell, self.provider, gateway=self.config.gateway)
        connection = endpoint.connection if endpoint is not None else None
        kind = shell.params.get("shell", "bash")
        async with SSHClient.open(shell) as ssh, contextlib.AsyncExitStack() as cleanup:
            executable = await resolve_executable(ssh, self.executable, self.managed_paths)
            if connection is not None and kind not in WINDOWS_SHELLS:
                # A launcher script (a Node shim) runs the real client as a child, which a
                # process-bound connection refuses; the CLI would then retry silently.
                head = await ssh.run(
                    f"head -c 2 -- {shlex.quote(executable)}", check=True, encoding=None
                )
                if head.stdout == b"#!":
                    raise RuntimeError(
                        f"{executable} is a launcher script, but a process-bound inference "
                        f"connection only reaches the launched process; put the native "
                        f"{self.executable} binary on PATH or provide the managed runtime bundle"
                    )
            home = None
            if endpoint is not None:
                windows = kind in WINDOWS_SHELLS
                make = (
                    powershell(
                        "(New-Item -ItemType Directory -Path (Join-Path "
                        "([System.IO.Path]::GetTempPath()) "
                        "([System.IO.Path]::GetRandomFileName()))).FullName"
                    )
                    if windows
                    else "mktemp -d"
                )
                made = await ssh.run(make, check=True, encoding=None)
                home = cast("bytes", made.stdout).decode().strip()
                remove = (
                    powershell(f"Remove-Item -Recurse -Force -LiteralPath {powershell_quote(home)}")
                    if windows
                    else f"rm -rf -- {shlex.quote(home)}"
                )
                cleanup.push_async_callback(ssh.run, remove, check=True)
            async with self.launch(
                run,
                ssh=ssh,
                executable=executable,
                endpoint=endpoint,
                home=home,
                prompt=prompt,
                tools=tools,
                screens=screens,
            ) as cli:
                logger.info("SSH exec %s CLI (%d chars)", self.executable, len(cli.command))
                returncode, stderr = await run_jsonl(
                    ssh,
                    cli.command,
                    cli.consume,
                    input_text=cli.stdin,
                    connections=(connection,) if connection is not None else (),
                )
        logger.info("exit=%s stderr=%d", returncode, len(stderr))
        cli.finish(returncode, stderr)

    @abstractmethod
    def launch(
        self,
        run: Run,
        *,
        ssh: SSHClient,
        executable: str,
        endpoint: ModelEndpoint | None,
        home: str | None,
        prompt: str,
        tools: list[Capability[MCPClient]],
        screens: list[Capability[RFBClient]],
    ) -> contextlib.AbstractAsyncContextManager[CLILaunch]:
        """This CLI's run for one rollout, its files in place for the block."""


def resolve_model_endpoint(
    shell: Capability[SSHClient],
    provider: Literal["anthropic", "openai"],
    *,
    gateway: bool,
) -> ModelEndpoint | None:
    """Where the CLI calls its model, or ``None`` to use the workspace's own login.

    The HUD gateway when ``gateway`` forces it or the provider has no key of its own, else the
    provider's API. A gateway key reaches the CLI through a connection bound to its process
    where the workspace supports one; any other key goes only to an unsandboxed workspace, and
    a sandboxed one is refused.
    """
    providers = _ProviderSettings()
    own = {"anthropic": providers.anthropic_api_key, "openai": providers.openai_api_key}[provider]
    platform = PlatformClient.from_settings()
    if gateway or (not own and platform.api_key):
        key = platform.require_key()
        if shell.params.get("process_connections"):
            connection = Connection(
                name="inference",
                capability=shell.name,
                url=platform.gateway_url,
                headers={"Authorization": f"Bearer {key}", **get_trace_headers()},
            )
            return ModelEndpoint(
                url=connection.client_url,
                key="hud-process-bound",
                headers={},
                gateway=True,
                connection=connection,
            )
        endpoint = ModelEndpoint(
            url=platform.gateway_url, key=key, headers=get_trace_headers(), gateway=True
        )
    elif own:
        url = {"anthropic": providers.anthropic_base_url, "openai": providers.openai_base_url}
        endpoint = ModelEndpoint(url=url[provider], key=own, headers={}, gateway=False)
    else:
        return None
    if shell.params.get("isolation") != "none":
        raise RuntimeError(
            f"the {shell.name!r} workspace is sandboxed, so it isn't given the agent's model "
            "key: give the workspace its own network (network=False or allowed_hosts) on a "
            "host with a process guard, so the agent relays its gateway key to the CLI's "
            "process"
        )
    return endpoint


async def resolve_executable(
    ssh: SSHClient,
    command: str,
    managed_paths: dict[str, str],
) -> str:
    """Resolve a CLI against the live SSH target: its runtime-bundle path, else its PATH."""
    if ssh.capability.params.get("shell", "bash") in WINDOWS_SHELLS:
        result = await ssh.run(
            powershell("[System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture"),
            check=True,
            encoding=None,
        )
        os_name = "windows"
        arch = cast("bytes", result.stdout).decode(errors="replace").strip().lower()
        platform = f"windows-{_normalize_arch(arch)}"
    else:
        result = await ssh.run(
            "uname -s; uname -m; "
            "if ls /lib/ld-musl-*.so.1 >/dev/null 2>&1; then echo musl; else echo gnu; fi",
            check=True,
            encoding=None,
        )
        system, machine, libc = (
            line.strip().lower()
            for line in cast("bytes", result.stdout).decode(errors="replace").splitlines()
        )
        if system not in ("darwin", "linux"):
            raise RuntimeError(f"unsupported SSH runtime operating system {system!r}")
        os_name = system
        platform = f"{os_name}-{_normalize_arch(machine)}"
        if os_name == "linux" and libc == "musl":
            platform += "-musl"

    managed = managed_paths.get(platform)
    if managed is not None:
        result = await ssh.run(f"test -x {shlex.quote(managed)}", check=False, encoding=None)
        if result.returncode == 0:
            return managed

    lookup = f"where.exe {command}" if os_name == "windows" else f"command -v -- {command}"
    result = await ssh.run(lookup, check=False, encoding=None)
    if result.returncode != 0:
        raise RuntimeError(
            f"{command} is unavailable for runtime platform {platform}; "
            "install it in the environment or provide a managed runtime bundle"
        )
    return cast("bytes", result.stdout).decode(errors="replace").splitlines()[0].strip()


def _normalize_arch(value: str) -> str:
    normalized = {
        "amd64": "x64",
        "x86_64": "x64",
        "x64": "x64",
        "arm64": "arm64",
        "aarch64": "arm64",
    }.get(value)
    if normalized is None:
        raise RuntimeError(f"unsupported SSH runtime architecture {value!r}")
    return normalized


def powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def powershell(script: str) -> str:
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


async def run_jsonl(
    ssh: SSHClient,
    command: str,
    consume: Callable[[str], None],
    *,
    input_text: str | None = None,
    connections: Sequence[Connection] = (),
) -> tuple[int, str]:
    process = await ssh.create_process(command, connections=connections)
    stderr_task = asyncio.create_task(process.stderr.read())
    try:
        if input_text is not None:
            process.stdin.write(input_text.encode())
            await process.stdin.drain()
            process.stdin.write_eof()
        while line := await process.stdout.readline():
            consume(line.decode(errors="replace"))
        await process.wait_closed()
        stderr = (await stderr_task).decode(errors="replace")
    except BaseException:
        process.close()
        stderr_task.cancel()
        await asyncio.gather(stderr_task, return_exceptions=True)
        with contextlib.suppress(OSError, TimeoutError, asyncssh.Error):
            async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
                await process.wait_closed()
        raise

    if process.returncode is None:
        raise RuntimeError("CLI process closed without an exit status")
    return process.returncode, stderr
