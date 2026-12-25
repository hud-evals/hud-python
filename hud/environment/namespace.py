"""Trusted namespace host for Workspace processes."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import socket
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import asyncssh

from hud.environment.utils import forward_output, splice
from hud.utils.process import ProcessGroup, ProcessOutput, ProcessResult, create_process_group_exec

if TYPE_CHECKING:
    from collections.abc import Sequence

if sys.platform != "win32":  # the pty a session runs on has no Windows analogue
    import pty

_AF_NETLINK = getattr(socket, "AF_NETLINK", 16)
_NETLINK_ROUTE = getattr(socket, "NETLINK_ROUTE", 0)
LOGGER = logging.getLogger("hud.environment.namespace")


async def read_bwrap_pid(info_read: int) -> int:
    """Read the child pid from bwrap's possibly chunked info document."""
    raw = b""
    document: dict[str, Any] | None = None
    async with asyncio.timeout(30.0):
        while chunk := await asyncio.to_thread(os.read, info_read, 4096):
            raw += chunk
            with contextlib.suppress(json.JSONDecodeError):
                document = json.loads(raw)
                break
    if document is None:
        raise RuntimeError("bubblewrap did not report its child pid")
    return int(document["child-pid"])


def _child_pids(pid: int) -> list[int]:
    children_file = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        return [int(child) for child in children_file.read_text().split()]
    except OSError:
        children = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                _, separator, suffix = (entry / "stat").read_text().rpartition(")")
                fields = suffix.split()
                if separator and int(fields[1]) == pid:
                    children.append(int(entry.name))
            except (OSError, IndexError, ValueError):
                continue
        return sorted(children)


# What a process can enter of a view, and the view's /proc entry that names it.
_ENTRIES = {"user": "ns/user", "mnt": "ns/mnt", "net": "ns/net", "cwd": "cwd"}


def unshare() -> str:
    """The path of util-linux unshare, which the sandbox runs on; no sandbox without it."""
    path = shutil.which("unshare")
    if path is None:
        raise RuntimeError("workspace sandboxes require unshare")
    return path


def _scope_proc_argv() -> list[str]:
    """A private mount namespace whose /proc is the pid namespace it is entered from."""
    return [unshare(), "--mount", "--propagation", "private", "--mount-proc", "--"]


@dataclass(frozen=True)
class Privileges:
    """What a sandboxed process gives up as it enters the sandbox.

    It always loses sys_admin, net_admin and net_raw from its capability
    bounding set; ``identity`` is the (uid, gid) it switches to, with no
    supplementary groups.
    """

    no_new_privs: bool = True
    identity: tuple[int, int] | None = None


def entry_argv(
    argv: list[str],
    *,
    into: list[tuple[str, str]],
    privileges: Privileges | None = None,
) -> list[str]:
    """The argv that runs ``argv`` entered into a view, under ``privileges`` when given.

    ``into`` pairs a namespace (``user``, ``ipc``, ``uts``, ``net``, ``pid``,
    ``mnt``) or ``cwd`` with the path that names it, such as
    ``/proc/<pid>/ns/mnt`` or ``/proc/self/fd/<descriptor>``. Entry runs
    ``enter.py`` from this interpreter, so the view supplies only ``argv``.
    """
    options = [value for kind, path in into for value in ("--enter", f"{kind}={path}")]
    if privileges is not None:
        options.append("--drop-capabilities")
        if privileges.no_new_privs:
            options.append("--no-new-privs")
        if privileges.identity is not None:
            options.extend(["--identity", "{}:{}".format(*privileges.identity)])
    script = str(Path(__file__).with_name("enter.py"))
    return [sys.executable, "-I", "-S", script, *options, "--", *argv]


async def start_holder(
    argv: list[str],
    *,
    bwrap: str,
    map_identities: bool = False,
    launcher_depth: int = 0,
) -> tuple[ProcessGroup, int]:
    """Start a bwrap holder whose payload prints ``ready``; the holder and its child's pid.

    ``launcher_depth`` counts the processes from the one ``argv`` starts down to
    bwrap's child, for a bwrap in a pid namespace of its own whose reported
    pid means nothing out here; 0 trusts the reported pid.
    """
    read_fd, write_fd = os.pipe()
    block_read = block_write = -1
    holder: ProcessGroup | None = None
    try:
        os.set_inheritable(write_fd, True)
        argv = list(argv)
        index = argv.index(bwrap) + 1
        argv[index:index] = ["--info-fd", str(write_fd)]
        if map_identities:
            block_read, block_write = os.pipe()
            os.set_inheritable(block_read, True)
            user_index = argv.index("--unshare-user-try")
            argv[user_index] = "--unshare-user"
            argv[user_index + 1 : user_index + 1] = [
                "--userns-block-fd",
                str(block_read),
            ]
        holder = await create_process_group_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            pass_fds=(write_fd, *((block_read,) if map_identities else ())),
        )
        os.close(write_fd)
        write_fd = -1
        if map_identities:
            os.close(block_read)
            block_read = -1
        pid = await read_bwrap_pid(read_fd)
        if launcher_depth:
            pid = holder.process.pid
            for _ in range(launcher_depth):
                children = await asyncio.to_thread(_child_pids, pid)
                if len(children) != 1:
                    raise RuntimeError(f"sandbox launcher {pid} has {len(children)} children")
                pid = children[0]
        if map_identities:
            await asyncio.to_thread(_map_identities, pid)
            await asyncio.to_thread(os.write, block_write, b"\n")
            os.close(block_write)
            block_write = -1
        assert holder.stdout is not None
        if await asyncio.wait_for(holder.stdout.readline(), 30.0) != b"ready\n":
            raise RuntimeError(await _holder_error(holder))
        return holder, pid
    except BaseException as exc:
        if holder is not None:
            with contextlib.suppress(Exception):
                await holder.terminate()
            if holder.stderr is not None:
                with contextlib.suppress(Exception):
                    detail = (
                        (await asyncio.wait_for(holder.stderr.read(2048), 1.0))
                        .decode(errors="replace")
                        .strip()
                    )
                    if detail:
                        exc.add_note(f"sandbox holder stderr: {detail}")
        raise
    finally:
        os.close(read_fd)
        for descriptor in (write_fd, block_read, block_write):
            if descriptor != -1:
                os.close(descriptor)


async def _end_holder(holder: ProcessGroup, pid: int) -> None:
    """End a holder by killing its placeholder ``pid``, letting bwrap and its launcher exit.

    Each process is then reaped by its parent. Killing the group instead would
    orphan the placeholder, and a pid 1 that never reaps it, such as a server
    serving as a container's init, keeps the group alive as a zombie until the
    group kill's grace period runs out.
    """
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    await holder.wait()


async def _holder_error(holder: ProcessGroup) -> str:
    if holder.stderr is None:
        return "sandbox holder did not become ready"
    detail = await holder.stderr.read(2048)
    return detail.decode(errors="replace").strip() or "sandbox holder did not become ready"


async def hold_view(
    argv: list[str],
    kinds: Sequence[Literal["user", "mnt", "net", "cwd"]],
    *,
    bwrap: str,
    map_identities: bool = False,
    launcher_depth: int = 0,
) -> tuple[list[tuple[str, str]], list[int]]:
    """Build a view with a bwrap holder and keep it open once the holder is gone.

    Payloads enter a view rather than run under bwrap: Ubuntu's AppArmor
    profile for bwrap strips capabilities from everything bwrap starts.
    Returns the ``entry_argv`` ``into`` for the view's ``kinds``, and the
    descriptors it names, which hold the view open until the caller passes
    them to that command and closes them.
    """
    holder, pid = await start_holder(
        argv, bwrap=bwrap, map_identities=map_identities, launcher_depth=launcher_depth
    )
    descriptors: list[int] = []
    try:
        descriptors.extend(os.open(f"/proc/{pid}/{_ENTRIES[kind]}", os.O_RDONLY) for kind in kinds)
    except BaseException:
        for descriptor in descriptors:
            os.close(descriptor)
        raise
    finally:
        await _end_holder(holder, pid)
    into: list[tuple[str, str]] = [
        (kind, f"/proc/self/fd/{descriptor}")
        for kind, descriptor in zip(kinds, descriptors, strict=True)
    ]
    return into, descriptors


def _map_identities(pid: int) -> None:
    """Map the caller's identities into ``pid``'s user namespace, as they are.

    Where only its own ids can be mapped, they are mapped to root: everything
    mapped is a namespace trusted code joins, and only root inside keeps its
    capabilities across exec.
    """
    proc = Path(f"/proc/{pid}")
    with contextlib.suppress(OSError):
        (proc / "setgroups").write_text("allow")
    for name, own in (("uid_map", os.geteuid()), ("gid_map", os.getegid())):
        identity_map = ""
        for line in (Path("/proc/self") / name).read_text().splitlines():
            start, _, length = line.split()
            identity_map += f"{start} {start} {length}\n"
        try:
            (proc / name).write_text(identity_map)
        except OSError:
            if name == "gid_map":
                with contextlib.suppress(OSError):
                    (proc / "setgroups").write_text("deny")
            try:
                (proc / name).write_text(f"0 {own} 1")
            except OSError:
                LOGGER.warning("could not map ids into the sandbox (%s)", name)


class NamespaceProcess:
    """A process launched by a ``NamespaceHost``."""

    def __init__(self, process: asyncssh.SSHClientProcess[bytes]) -> None:
        self._process = process
        self.stdin = process.stdin
        self.stdout = process.stdout
        self.stderr = process.stderr

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    async def wait(self) -> int:
        """Drain stdout and stderr and return the process exit code."""
        result = await self._process.wait()
        return result.returncode if result.returncode is not None else 255

    async def wait_status(self) -> int:
        """Wait for exit while the caller consumes stdout and stderr."""
        await self._process.wait_closed()
        return self._process.returncode if self._process.returncode is not None else 255

    async def terminate(self) -> None:
        self._process.channel.close()
        with contextlib.suppress(Exception):
            await self._process.wait_closed()

    async def complete(self, *, max_wait: float | None = None) -> ProcessResult:
        try:
            result = await self._process.wait(timeout=max_wait)
        except asyncssh.TimeoutError as exc:
            await self.terminate()
            stdout, stderr = exc.stdout or b"", exc.stderr or b""
            assert isinstance(stdout, bytes) and isinstance(stderr, bytes)
            return ProcessResult(exc.returncode, stdout, stderr, True)
        stdout, stderr = result.stdout or b"", result.stderr or b""
        assert isinstance(stdout, bytes) and isinstance(stderr, bytes)
        return ProcessResult(result.returncode, stdout, stderr)

    async def resize(self, width: int, height: int, pixwidth: int, pixheight: int) -> None:
        self._process.change_terminal_size(width, height, pixwidth, pixheight)


async def _relay_stdin(reader: asyncssh.SSHReader[bytes], writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    finally:
        writer.close()


class NamespaceHost:
    """Client for the trusted process which owns a Workspace namespace."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self._connection: asyncssh.SSHClientConnection | None = None
        self._listeners: list[asyncio.AbstractServer] = []
        self._handlers: set[asyncio.Task[None]] = set()

    async def connect(self) -> None:
        if self._connection is not None:
            return
        self._connection = await self._open_connection()

    async def _open_connection(self) -> asyncssh.SSHClientConnection:
        sock = socket.socket(socket.AF_UNIX)
        sock.setblocking(False)
        try:
            await asyncio.get_running_loop().sock_connect(sock, str(self.socket_path))
            return await asyncssh.connect(
                sock=sock,
                username="hud",
                known_hosts=None,
                encoding=None,
            )
        except BaseException:
            sock.close()
            raise

    async def close(self) -> None:
        for listener in self._listeners:
            listener.close()
        for handler in self._handlers:
            handler.cancel()
        await asyncio.gather(*self._handlers, return_exceptions=True)
        self._handlers.clear()
        for listener in self._listeners:
            await listener.wait_closed()
        self._listeners.clear()
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
            await connection.wait_closed()

    async def forward(self, port: int) -> None:
        async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            task = asyncio.current_task()
            if task is not None:
                self._handlers.add(task)
            try:
                await _to_unix(reader, writer, _port_socket(self.socket_path, port))
            finally:
                if task is not None:
                    self._handlers.discard(task)

        self._listeners.append(
            await asyncio.start_server(
                accept,
                "0.0.0.0",  # noqa: S104 - publish into the host network
                port,
            )
        )

    async def spawn(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        mount_view: Literal["workspace", "host"] | list[str] = "workspace",
        tty: bool = False,
        terminal_size: tuple[int, int, int, int] = (80, 24, 0, 0),
        persistent: bool = False,
        scope: Literal["session", "environment"] = "session",
        session_owned: bool = False,
        privileges: Privileges | None = None,
    ) -> NamespaceProcess:
        connection = self._require_connection()
        request = json.dumps(
            {
                "argv": argv,
                "cwd": str(cwd),
                "env": env,
                "mount_view": mount_view,
                "persistent": persistent,
                "scope": scope,
                "session_owned": session_owned,
                "privileges": None if privileges is None else asdict(privileges),
            }
        )
        if tty:
            process = await connection.create_process(
                request,
                request_pty=True,
                term_type="xterm",
                term_size=terminal_size,
                encoding=None,
            )
        else:
            process = await connection.create_process(request, encoding=None)
        return NamespaceProcess(process)

    async def terminate_sessions(self) -> None:
        connection = await self._open_connection()
        try:
            result = await connection.run(
                json.dumps({"operation": "terminate_sessions"}),
                check=False,
                encoding=None,
            )
        finally:
            connection.close()
            await connection.wait_closed()
        if result.returncode != 0:
            stderr = result.stderr or b""
            assert isinstance(stderr, bytes)
            detail = stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(detail or "failed to terminate workspace sessions")

    def _require_connection(self) -> asyncssh.SSHClientConnection:
        if self._connection is None:
            raise RuntimeError("workspace namespace host is not connected")
        return self._connection


class _NoAuth(asyncssh.SSHServer):
    def begin_auth(self, username: str) -> bool:
        return False


def _port_socket(control_socket: Path, port: int) -> Path:
    return control_socket.with_name(f"port-{port}.sock")


async def _to_unix(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    path: Path,
) -> None:
    try:
        peer_reader, peer_writer = await asyncio.open_unix_connection(path)
    except OSError:
        writer.close()
        await writer.wait_closed()
        return
    await splice((reader, writer), (peer_reader, peer_writer))


async def _to_port(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    port: int,
) -> None:
    try:
        peer_reader, peer_writer = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        writer.close()
        await writer.wait_closed()
        return
    await splice((reader, writer), (peer_reader, peer_writer))


class _NamespaceHost:
    def __init__(
        self,
        socket_path: Path,
        *,
        setup_loopback: bool,
        holder_argv: list[str],
        bwrap: str,
        launcher_depth: int,
        map_identities: bool,
        ports: frozenset[int],
    ) -> None:
        self.socket_path = socket_path
        self.setup_loopback = setup_loopback
        self.holder_argv = holder_argv
        self.bwrap = bwrap
        self.launcher_depth = launcher_depth
        self.map_identities = map_identities
        self.ports = ports
        self.holders: dict[Literal["session", "environment"], tuple[ProcessGroup, int]] = {}
        self.sessions: list[ProcessGroup] = []
        self.forwarders: list[asyncio.AbstractServer] = []

    async def serve(self) -> None:
        server: asyncssh.SSHAcceptor | None = None
        try:
            if self.setup_loopback:
                self._enable_loopback()
            for scope in ("session", "environment"):
                self.holders[scope] = await start_holder(
                    self.holder_argv,
                    bwrap=self.bwrap,
                    map_identities=self.map_identities,
                    launcher_depth=self.launcher_depth,
                )
            with contextlib.suppress(FileNotFoundError):
                self.socket_path.unlink()
            listener = socket.socket(socket.AF_UNIX)
            listener.bind(str(self.socket_path))
            listener.listen()
            listener.setblocking(False)
            self.socket_path.chmod(0o600)
            for port in sorted(self.ports):
                path = _port_socket(self.socket_path, port)
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                self.forwarders.append(
                    await asyncio.start_unix_server(
                        lambda reader, writer, port=port: _to_port(
                            reader,
                            writer,
                            port,
                        ),
                        path,
                    )
                )
                path.chmod(0o600)
            server = await asyncssh.listen(
                sock=listener,
                server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
                server_factory=_NoAuth,
                process_factory=self._handle,
                max_startups=None,
                max_sessions=None,
                encoding=None,
            )
            sys.stdout.write(json.dumps({"holder_pid": self.holders["session"][1]}) + "\n")
            sys.stdout.flush()
            # The server holds stdin open for as long as it is alive, so a
            # server that dies without discarding the sandbox still ends it.
            await asyncio.to_thread(sys.stdin.buffer.read)
        finally:
            if server is not None:
                server.close()
                await server.wait_closed()
            await self.stop()

    async def stop(self) -> None:
        for server in self.forwarders:
            server.close()
        for server in self.forwarders:
            await server.wait_closed()
        self.forwarders.clear()
        for port in self.ports:
            with contextlib.suppress(FileNotFoundError):
                _port_socket(self.socket_path, port).unlink()
        holders = tuple(self.holders.values())
        self.holders.clear()
        await asyncio.gather(*(_end_holder(holder, pid) for holder, pid in holders))
        with contextlib.suppress(FileNotFoundError):
            self.socket_path.unlink()

    async def _handle(self, process: asyncssh.SSHServerProcess[bytes]) -> None:
        try:
            if process.command is None:
                raise ValueError("spawn request required")
            request: dict[str, Any] = json.loads(process.command)
            if request.get("operation") == "terminate_sessions":
                await self._terminate_sessions()
                process.exit(0)
            else:
                process.exit(await self._spawn(request, process))
        except Exception as exc:
            if not process.channel.is_closing():
                notes = getattr(exc, "__notes__", ())
                process.stderr.write("\n".join([f"{type(exc).__name__}: {exc}", *notes]).encode())
                process.exit(1)
        await process.wait_closed()

    async def _terminate_sessions(self) -> None:
        sessions, self.sessions = self.sessions, []
        await asyncio.gather(*(session.terminate() for session in sessions))

    async def _spawn(
        self,
        request: dict[str, Any],
        channel: asyncssh.SSHServerProcess[bytes],
    ) -> int:
        mount_view = request["mount_view"]
        scope = request["scope"]
        if scope not in ("session", "environment"):
            raise ValueError(f"unknown process scope {scope!r}")
        if scope == "environment" and mount_view == "workspace":
            raise ValueError("environment processes require a mount view of their own")
        held = self.holders.get(scope)
        if held is None:
            raise RuntimeError(f"workspace {scope} holder is not running")
        _, holder_pid = held
        in_scope = [(kind, f"/proc/{holder_pid}/ns/{kind}") for kind in ("pid", "uts", "ipc")]
        command_prefix: list[str] = []
        view_fds: list[int] = []
        match mount_view:
            case "workspace":
                mount = [("mnt", f"/proc/{holder_pid}/ns/mnt"), ("cwd", f"/proc/{holder_pid}/cwd")]
            case "host":
                mount = []
                command_prefix = _scope_proc_argv()
            case list():
                mount, view_fds = await hold_view(
                    entry_argv([*_scope_proc_argv(), *mount_view], into=in_scope),
                    ["mnt", "cwd"],
                    bwrap=self.bwrap,
                    launcher_depth=2,
                )
            case _:
                raise ValueError(f"unknown mount view {mount_view!r}")
        privileges: Privileges | None = None
        if request["privileges"] is not None:
            identity = request["privileges"]["identity"]
            privileges = Privileges(
                no_new_privs=request["privileges"]["no_new_privs"],
                identity=None if identity is None else (identity[0], identity[1]),
            )
        argv = entry_argv(
            [*command_prefix, *request["argv"]],
            into=[*in_scope, *mount],
            privileges=privileges,
        )
        process: ProcessGroup | None = None
        outputs: list[ProcessOutput] = []
        output_tasks: list[asyncio.Task[None]] = []
        stdin_task: asyncio.Task[None] | None = None
        if channel.term_type:
            master_fd = slave_fd = stdin_fd = stdout_fd = -1
            try:
                master_fd, slave_fd = pty.openpty()
                process = await create_process_group_exec(
                    *argv,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    cwd=request["cwd"],
                    env=request["env"],
                    pass_fds=view_fds,
                )
                os.close(slave_fd)
                slave_fd = -1
                stdin_fd = os.dup(master_fd)
                stdout_fd = os.dup(master_fd)
                os.close(master_fd)
                master_fd = -1

                descriptor, stdin_fd = stdin_fd, -1
                await channel.redirect_stdin(descriptor)
                descriptor, stdout_fd = stdout_fd, -1
                output = ProcessOutput(descriptor)
                outputs.append(output)
                await output.start()
                output_tasks.append(
                    asyncio.create_task(forward_output(output.reader, channel.stdout))
                )
            except BaseException as exc:
                for output in outputs:
                    output.finish()
                for task in output_tasks:
                    task.cancel()
                await asyncio.gather(*output_tasks, return_exceptions=True)
                if process is not None:
                    try:
                        await process.terminate()
                    except Exception as cleanup_exc:
                        exc.add_note(f"failed to terminate spawned process: {cleanup_exc}")
                raise
            finally:
                for descriptor in (master_fd, slave_fd, stdin_fd, stdout_fd, *view_fds):
                    if descriptor != -1:
                        os.close(descriptor)
        else:
            stdout_read = stdout_write = -1
            stderr_read = stderr_write = -1
            try:
                stdout_read, stdout_write = os.pipe()
                stderr_read, stderr_write = os.pipe()
                process = await create_process_group_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=stdout_write,
                    stderr=stderr_write,
                    cwd=request["cwd"],
                    env=request["env"],
                    pass_fds=view_fds,
                )

                os.close(stdout_write)
                stdout_write = -1
                os.close(stderr_write)
                stderr_write = -1

                assert process.process.stdin is not None
                stdin_task = asyncio.create_task(_relay_stdin(channel.stdin, process.process.stdin))
                outputs = [
                    ProcessOutput(stdout_read),
                    ProcessOutput(stderr_read),
                ]
                stdout_read = stderr_read = -1
                for output, writer in zip(outputs, (channel.stdout, channel.stderr), strict=True):
                    await output.start()
                    output_tasks.append(asyncio.create_task(forward_output(output.reader, writer)))
            except BaseException as exc:
                for output in outputs:
                    output.finish()
                stream_tasks = [*output_tasks, *([stdin_task] if stdin_task is not None else [])]
                for task in stream_tasks:
                    task.cancel()
                await asyncio.gather(*stream_tasks, return_exceptions=True)
                if process is not None:
                    try:
                        await process.terminate()
                    except Exception as cleanup_exc:
                        exc.add_note(f"failed to terminate spawned process: {cleanup_exc}")
                raise
            finally:
                for descriptor in (
                    stdout_read,
                    stdout_write,
                    stderr_read,
                    stderr_write,
                    *view_fds,
                ):
                    if descriptor != -1:
                        os.close(descriptor)
        assert process is not None
        if request["session_owned"]:
            self.sessions.append(process)
        wait_task = asyncio.create_task(process.wait())
        closed_task = asyncio.create_task(channel.channel.wait_closed())
        try:
            pending = {wait_task, closed_task, *output_tasks}
            if stdin_task is not None:
                pending.add(stdin_task)
            while True:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done - {wait_task, closed_task}:
                    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                        task.result()
                if closed_task in done and not wait_task.done():
                    await process.terminate()
                if wait_task.done() or closed_task in done:
                    break
            returncode = await wait_task
            if not request["persistent"]:
                await process.terminate()
            for output in outputs:
                output.finish()
            await asyncio.gather(*output_tasks)
            if stdin_task is not None and stdin_task.done():
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    stdin_task.result()
            return returncode
        except BaseException as exc:
            try:
                await process.terminate()
            except Exception as cleanup_exc:
                exc.add_note(f"failed to terminate spawned process: {cleanup_exc}")
            raise
        finally:
            for output in outputs:
                output.finish()
            tasks = [wait_task, closed_task, *output_tasks]
            if stdin_task is not None:
                tasks.append(stdin_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _enable_loopback() -> None:
        request = struct.pack(
            "IHHIIBBHiII",
            32,
            16,
            5,
            1,
            os.getpid(),
            socket.AF_UNSPEC,
            0,
            0,
            socket.if_nametoindex("lo"),
            1,
            1,
        )
        with socket.socket(_AF_NETLINK, socket.SOCK_RAW, _NETLINK_ROUTE) as route:
            route.send(request)
            reply = route.recv(4096)
        _, message_type, _, _, _ = struct.unpack_from("IHHII", reply)
        if message_type == 2:
            error = struct.unpack_from("i", reply, 16)[0]
            if error:
                raise OSError(-error, os.strerror(-error))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("socket", type=Path)
    parser.add_argument("--setup-loopback", action="store_true")
    parser.add_argument("--port", action="append", type=int, default=[])
    args = parser.parse_args()
    config = json.loads(sys.stdin.buffer.readline())
    asyncio.run(
        _NamespaceHost(
            args.socket,
            setup_loopback=args.setup_loopback,
            holder_argv=config["holder_argv"],
            bwrap=config["bwrap"],
            launcher_depth=config["launcher_depth"],
            map_identities=config["map_identities"],
            ports=frozenset(args.port),
        ).serve()
    )


if __name__ == "__main__":
    main()
