from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import posixpath
import shlex
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import asyncssh
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import to_jsonable_python

from hud.types.capability import Action, Capability

from .base import opened

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from .connection import Connection


SSH_RECONNECT_ATTEMPTS = 3
SSH_RECONNECT_BASE_DELAY_S = 0.25
SSH_SESSION_CLOSE_TIMEOUT_S = 5.0
PROCESS_CONNECTIONS_REQUEST = "HUD_PROCESS_CONNECTIONS"

ShellVariableName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


class SSHConnectionError(ConnectionError):
    """SSH transport was unavailable for an operation."""


class SSH(Capability):
    """An SSH daemon with publickey auth."""

    protocol: Literal["ssh"] = "ssh"
    host_pubkey: str
    user: str = "agent"
    client_key: str | None = None
    client_key_path: Path | None = None
    shell: str = "cmd" if sys.platform == "win32" else "bash"
    cwd: str | None = None
    isolation: Literal["bwrap", "none"] | None = None
    process_connections: bool = False

    def open(self) -> AbstractAsyncContextManager[SSHClient]:
        """A connection to the daemon, closed on exit."""
        return opened(partial(SSHClient.connect, self))


class File(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    path: str = Field(pattern=r"^(/|\\\\|[A-Za-z]:[\\/])")
    content: bytes
    executable: bool = False


class Command(Action):
    """``files`` written as the shell's user, then ``command`` run; PowerShell on Windows."""

    model_config = ConfigDict(extra="forbid")

    protocol: Literal["ssh"] = "ssh"
    files: list[File] = Field(default_factory=list)
    command: str = ""
    env: dict[ShellVariableName, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _does_something(self) -> Self:
        if not self.command and not self.files:
            raise ValueError("needs a command or files to write")
        return self


class SSHClient:
    """A live connection to an ``SSH`` capability."""

    def __init__(self, capability: SSH, conn: asyncssh.SSHClientConnection) -> None:
        self.capability = capability
        self._conn = conn
        self._reconnect_lock = asyncio.Lock()
        self._closing = False

    @classmethod
    async def connect(cls, cap: SSH) -> Self:
        try:
            connection = await cls._connect(cap)
        except (ConnectionError, asyncssh.ConnectionLost) as exc:
            raise SSHConnectionError("SSH connection failed during handshake") from exc
        return cls(cap, connection)

    @staticmethod
    async def _connect(cap: SSH) -> asyncssh.SSHClientConnection:
        client_keys: list[Any] | None = None
        if cap.client_key is not None:
            client_keys = [asyncssh.import_private_key(cap.client_key)]
        elif cap.client_key_path is not None:
            client_keys = [cap.client_key_path]
        return await asyncssh.connect(
            *cap.address,
            username=cap.user,
            client_keys=client_keys,
            known_hosts=None,
            errors="replace",
            keepalive_interval=15,
            keepalive_count_max=4,
        )

    @property
    def conn(self) -> asyncssh.SSHClientConnection:
        return self._conn

    async def create_process(
        self,
        command: str,
        *,
        connections: Sequence[Connection] = (),
    ) -> asyncssh.SSHClientProcess[bytes]:
        """Open a binary exec channel, reconnecting a dropped transport first."""
        if connections and not self.capability.process_connections:
            raise ValueError("SSH capability does not support process-bound connections")
        if mismatched := [
            connection.name
            for connection in connections
            if connection.capability != self.capability.name
        ]:
            raise ValueError(
                f"connections do not belong to SSH capability {self.capability.name!r}: "
                f"{', '.join(mismatched)}"
            )
        try:
            conn = await self._connection()
            kwargs: dict[str, Any] = {"encoding": None}
            if connections:
                kwargs["env"] = {
                    PROCESS_CONNECTIONS_REQUEST: json.dumps(
                        to_jsonable_python(connections),
                        separators=(",", ":"),
                    )
                }
            return await conn.create_process(command, **kwargs)
        except asyncssh.ChannelOpenError as exc:
            raise SSHConnectionError("SSH server rejected the session") from exc
        except asyncssh.ConnectionLost as exc:
            raise SSHConnectionError("SSH connection lost while opening the session") from exc
        except SSHConnectionError:
            raise
        except (OSError, asyncssh.Error) as exc:
            if self._conn.is_closed():
                raise SSHConnectionError("SSH connection lost while opening the session") from exc
            raise

    async def run(self, *args: object, **kwargs: Any) -> asyncssh.SSHCompletedProcess:
        """Run one command, reconnecting first when the transport is closed."""
        run_kwargs = dict(kwargs)
        timeout = run_kwargs.pop("timeout", None)
        check = bool(run_kwargs.pop("check", False))
        conn: asyncssh.SSHClientConnection | None = None
        process = None
        try:
            async with asyncio.timeout(timeout):
                conn = await self._connection()
                process = await conn.create_process(*args, **run_kwargs)
                completed = await process.wait(check=check, timeout=None)
            if completed.returncode is None:
                conn.close()
                raise SSHConnectionError("SSH command ended without an exit status")
            return completed
        except (TimeoutError, asyncio.CancelledError):
            if process is not None:
                try:
                    process.terminate()
                except (OSError, asyncssh.Error):
                    process.close()
                try:
                    async with asyncio.timeout(SSH_SESSION_CLOSE_TIMEOUT_S):
                        await process.wait_closed()
                except (OSError, TimeoutError, asyncssh.Error):
                    process.close()
                    with contextlib.suppress(OSError, TimeoutError, asyncssh.Error):
                        async with asyncio.timeout(SSH_SESSION_CLOSE_TIMEOUT_S):
                            await process.wait_closed()
            raise
        except asyncssh.ChannelOpenError as exc:
            raise SSHConnectionError("SSH server rejected the session") from exc
        except asyncssh.ConnectionLost as exc:
            raise SSHConnectionError("SSH connection lost during operation") from exc
        except SSHConnectionError:
            raise
        except (OSError, asyncssh.Error) as exc:
            if conn is not None and conn.is_closed():
                raise SSHConnectionError("SSH connection lost during operation") from exc
            raise

    async def _connection(self) -> asyncssh.SSHClientConnection:
        if self._closing:
            raise SSHConnectionError("SSH client is closed")
        if not self._conn.is_closed():
            return self._conn

        async with self._reconnect_lock:
            if self._closing:
                raise SSHConnectionError("SSH client is closed")
            if not self._conn.is_closed():
                return self._conn

            last_error: Exception | None = None
            for attempt in range(SSH_RECONNECT_ATTEMPTS):
                if self._closing:
                    raise SSHConnectionError("SSH client is closed")
                try:
                    conn = await self._connect(self.capability)
                except (OSError, asyncssh.Error) as exc:
                    last_error = exc
                    if self._closing:
                        raise SSHConnectionError("SSH client is closed") from exc
                    if attempt + 1 < SSH_RECONNECT_ATTEMPTS:
                        await asyncio.sleep(SSH_RECONNECT_BASE_DELAY_S * 2**attempt)
                    continue
                if self._closing:
                    conn.close()
                    await conn.wait_closed()
                    raise SSHConnectionError("SSH client is closed")
                self._conn = conn
                return conn
            raise SSHConnectionError(
                f"SSH reconnect failed after {SSH_RECONNECT_ATTEMPTS} attempts"
            ) from last_error

    async def read_text(self, path: str, *, timeout_s: float | None = None) -> str:
        return (await self.read_bytes(path, timeout_s=timeout_s)).decode("utf-8", errors="replace")

    async def read_bytes(self, path: str, *, timeout_s: float | None = None) -> bytes:
        if self.is_windows:
            quoted = powershell_quote(path)
            script = f"[Convert]::ToBase64String([IO.File]::ReadAllBytes({quoted}))"
            result = await self.run(powershell(script), check=True, timeout=timeout_s)
            return base64.b64decode(cast("str", result.stdout))
        result = await self.run(
            f"cat -- {shlex.quote(path)}",
            check=True,
            encoding=None,
            timeout=timeout_s,
        )
        return cast("bytes", result.stdout)

    async def write_text(
        self,
        path: str,
        content: str,
        *,
        timeout_s: float | None = None,
    ) -> None:
        await self.write_bytes(path, content.encode(), timeout_s=timeout_s)

    async def write_bytes(
        self,
        path: str,
        content: bytes,
        *,
        executable: bool = False,
        timeout_s: float | None = None,
    ) -> None:
        """Write a file and the folders it needs, through the exec channel's stdin."""
        if self.is_windows:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_s if timeout_s is not None else None

            def remaining_timeout() -> float | None:
                return None if deadline is None else max(0.0, deadline - loop.time())

            quoted = powershell_quote(path)
            truncate = (
                f"$p=[IO.Path]::GetFullPath({quoted});"
                "[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($p));"
                "[IO.File]::WriteAllBytes($p,[byte[]]@())"
            )
            await self.run(
                powershell(truncate), check=True, encoding=None, timeout=remaining_timeout()
            )
            for offset in range(0, len(content), 6144):
                payload = base64.b64encode(content[offset : offset + 6144]).decode("ascii")
                script = (
                    f"$b=[Convert]::FromBase64String('{payload}');"
                    f"$f=[IO.File]::Open({quoted},[IO.FileMode]::Append,"
                    "[IO.FileAccess]::Write,[IO.FileShare]::Read);"
                    "try{$f.Write($b,0,$b.Length)}finally{$f.Dispose()}"
                )
                await self.run(
                    powershell(script), check=True, encoding=None, timeout=remaining_timeout()
                )
            return
        stdin: dict[str, Any] = {"input": content} if content else {"stdin": asyncssh.DEVNULL}
        quoted = shlex.quote(path)
        script = f"mkdir -p {shlex.quote(posixpath.dirname(path) or '.')} && cat > {quoted}"
        if executable:
            script += f" && chmod +x {quoted}"
        await self.run(script, check=True, encoding=None, timeout=timeout_s, **stdin)

    async def listdir(self, path: str, *, timeout_s: float | None = None) -> list[str]:
        if self.is_windows:
            script = f"Get-ChildItem -Force -Name -LiteralPath {powershell_quote(path)}"
            command = powershell(script)
        else:
            command = f"ls -1A -- {shlex.quote(path)}"
        result = await self.run(command, check=True, encoding="utf-8", timeout=timeout_s)
        return sorted(cast("str", result.stdout).splitlines())

    def command(self, script: str, env: Mapping[str, str]) -> str:
        """``script`` with ``env`` set, for the capability's shell; PowerShell on Windows."""
        if self.is_windows:
            values = (f"$env:{name}={powershell_quote(value)}\n" for name, value in env.items())
            return powershell("".join(values) + script)
        values = (f"export {name}={shlex.quote(value)}\n" for name, value in env.items())
        return "".join(values) + script

    @property
    def is_windows(self) -> bool:
        return self.capability.shell in ("cmd", "powershell")

    async def close(self) -> None:
        self._closing = True
        async with self._reconnect_lock:
            self._conn.close()
            await self._conn.wait_closed()


def powershell(script: str) -> str:
    setup = (
        "$ProgressPreference='SilentlyContinue';$OutputEncoding=[Console]::InputEncoding="
        "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)\n"
    )
    encoded = base64.b64encode((setup + script).encode("utf-16-le")).decode("ascii")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


def powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
