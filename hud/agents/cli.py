import asyncio
import contextlib
import logging
import re
import secrets
import shlex
import subprocess
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, cast, final

import asyncssh
from pydantic import Field, field_validator
from pydantic_core import PydanticUseDefault
from typing_extensions import TypeVar

from hud.agents.types import CLIConfig
from hud.capabilities import Connection, MCPClient, RFBClient, SSHClient
from hud.capabilities.ssh import powershell, powershell_quote
from hud.settings import HudSettings
from hud.telemetry.context import get_trace_headers
from hud.types.agent import Agent
from hud.types.capability import Capability
from hud.types.trace import Run
from hud.utils.platform import PlatformClient

CLIConfigT_co = TypeVar("CLIConfigT_co", bound=CLIConfig, covariant=True, default=CLIConfig)

logger = logging.getLogger(__name__)

PROCESS_CLOSE_TIMEOUT_S = 5.0
MCP_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")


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
    """One CLI run: what it runs, its stdin, and how its JSON-lines output becomes trace steps."""

    argv: list[str]
    env: dict[str, str]
    stdin: str
    consume: Callable[[str], None]
    finish: Callable[[int, str], None]


class CLIAgent(Agent[CLIConfigT_co]):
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
        async with SSHClient.open(shell) as ssh, contextlib.AsyncExitStack() as cleanup:
            executable = await resolve_executable(ssh, self.executable, self.managed_paths)
            if connection is not None and not ssh.is_windows:
                head = await ssh.run(
                    f"head -c 2 -- {shlex.quote(executable)}", check=True, encoding=None
                )
                if head.stdout == b"#!":
                    raise RuntimeError(
                        f"{executable} is a launcher script, but a process-bound inference "
                        f"connection only reaches the launched process; put the native "
                        f"{self.executable} binary on PATH or provide the managed runtime bundle"
                    )
            make = (
                powershell(
                    "(New-Item -ItemType Directory -Path (Join-Path "
                    "([System.IO.Path]::GetTempPath()) "
                    "([System.IO.Path]::GetRandomFileName()))).FullName"
                )
                if ssh.is_windows
                else "mktemp -d"
            )
            made = await ssh.run(make, check=True, encoding=None)
            run_dir = cast("bytes", made.stdout).decode().strip()
            remove = (
                powershell(f"Remove-Item -Recurse -Force -LiteralPath {powershell_quote(run_dir)}")
                if ssh.is_windows
                else f"rm -rf -- {shlex.quote(run_dir)}"
            )
            cleanup.push_async_callback(ssh.run, remove, check=True)
            async with self.launch(
                run,
                ssh=ssh,
                executable=executable,
                endpoint=endpoint,
                run_dir=run_dir,
                prompt=prompt,
                tools=tools,
                screens=screens,
            ) as cli:
                taken = {name.casefold() for name in cli.env}
                if clash := sorted(name for name in self.config.env if name.casefold() in taken):
                    raise ValueError(f"the agent sets {', '.join(clash)} itself")
                stdin_path = f"{run_dir}/stdin"
                await ssh.write_text(stdin_path, cli.stdin)
                command = cli_command(ssh, cli.argv, {**cli.env, **self.config.env}, stdin_path)
                logger.info("SSH exec %s CLI (%d chars)", self.executable, len(command))
                returncode, stderr = await run_jsonl(
                    ssh,
                    command,
                    cli.consume,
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
        run_dir: str,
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
    """Where the CLI calls its model, or ``None`` to use the workspace's own login."""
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
                key=secrets.token_urlsafe(32),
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
    if ssh.is_windows:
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


def cli_command(
    ssh: SSHClient, argv: Sequence[str], env: Mapping[str, str], stdin_path: str
) -> str:
    """The line that runs ``argv`` on the file at ``stdin_path``, for its exit status."""
    if ssh.is_windows:
        executable, *args = argv
        variables = {**env, "ARGV": subprocess.list2cmdline(args)}
        statements = [
            *(f"$env:{name}={powershell_quote(value)}" for name, value in variables.items()),
            f"Get-Content -Raw -Encoding UTF8 -LiteralPath {powershell_quote(stdin_path)} | "
            f"& {powershell_quote(executable)} --% %ARGV%",
            "exit $LASTEXITCODE",
        ]
        return powershell("\n".join(statements))
    assignments = " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())
    return (
        f'export PATH="$HOME/.local/bin:$PATH"; '
        f"exec env {assignments} {shlex.join(argv)} < {shlex.quote(stdin_path)}"
    )


async def run_jsonl(
    ssh: SSHClient,
    command: str,
    consume: Callable[[str], None],
    *,
    connections: Sequence[Connection] = (),
) -> tuple[int, str]:
    process = await ssh.create_process(command, connections=connections)
    stderr_task = asyncio.create_task(process.stderr.read())
    try:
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
