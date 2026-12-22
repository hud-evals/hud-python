"""Workspace: a directory + bwrap-isolated SSH server."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import logging
import os
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import asyncssh

from hud.capabilities.base import Capability
from hud.capabilities.ssh import PROCESS_CONNECTIONS_REQUEST
from hud.environment.egress import (
    VISITOR_PORT,
    Egress,
    Peer,
    bind_addresses,
    hosts_text,
    proxy_environment,
)
from hud.environment.file_tracker import FileTracker, serve_file_tracking
from hud.environment.namespace import (
    NamespaceHost,
    NamespaceProcess,
    Privileges,
    entry_argv,
    hold_view,
    unshare,
)
from hud.environment.process_guard import ProcessConnectionGuard, process_connections_supported
from hud.environment.utils import forward_output
from hud.utils.deprecation import warn_deprecated, warn_outside_hud
from hud.utils.process import ProcessGroup, ProcessOutput, ProcessResult, create_process_group_exec

if sys.platform != "win32":  # the pty a session runs on has no Windows analogue
    import fcntl
    import pty
    import termios

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Collection, Mapping, Sequence

LOGGER = logging.getLogger("hud.environment.workspace")

_PROCESS_CLOSE_TIMEOUT_S = 5.0
_SANDBOX_TMP = "/tmp"  # noqa: S108
_CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_THREAD_SUSPEND_RESUME = 0x0002
_TH32CS_SNAPTHREAD = 0x00000004
_INVALID_DWORD = 0xFFFFFFFF


def _process_guard_interpreter() -> str | None:
    candidates = (
        Path("/usr/bin/python3"),
        Path("/usr/local/bin/python3"),
        Path(sys.executable).resolve(),
    )
    return next(
        (
            str(candidate)
            for candidate in dict.fromkeys(candidates)
            if candidate.is_file()
            and os.access(candidate, os.X_OK)
            and candidate.is_relative_to("/usr")
        ),
        None,
    )


def _guarded_process_argv(
    interpreter: str,
    guard: ProcessConnectionGuard,
    argv: Sequence[str],
    *,
    identity: tuple[int, int] | None,
) -> list[str]:
    """``argv`` under the process-connection guard, which drops it to ``identity`` once guarded.

    The guard itself stays out of reach of the identity it drops to.
    """
    return [
        interpreter,
        guard.sandbox_helper,
        "--backend",
        guard.backend,
        *(("--identity", "{}:{}".format(*identity)) if identity is not None else ()),
        guard.sandbox_socket,
        "--",
        *argv,
    ]


class _WindowsJob:
    """Windows Job Object which owns a subprocess and all of its descendants."""

    def __init__(self, kernel32: Any | None = None) -> None:
        from ctypes import wintypes

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("per_process_user_time_limit", ctypes.c_longlong),
                ("per_job_user_time_limit", ctypes.c_longlong),
                ("limit_flags", wintypes.DWORD),
                ("minimum_working_set_size", ctypes.c_size_t),
                ("maximum_working_set_size", ctypes.c_size_t),
                ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("read_operation_count", ctypes.c_ulonglong),
                ("write_operation_count", ctypes.c_ulonglong),
                ("other_operation_count", ctypes.c_ulonglong),
                ("read_transfer_count", ctypes.c_ulonglong),
                ("write_transfer_count", ctypes.c_ulonglong),
                ("other_transfer_count", ctypes.c_ulonglong),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("basic_limit_information", BasicLimitInformation),
                ("io_info", IoCounters),
                ("process_memory_limit", ctypes.c_size_t),
                ("job_memory_limit", ctypes.c_size_t),
                ("peak_process_memory_used", ctypes.c_size_t),
                ("peak_job_memory_used", ctypes.c_size_t),
            ]

        class ThreadEntry(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("usage_count", wintypes.DWORD),
                ("thread_id", wintypes.DWORD),
                ("owner_process_id", wintypes.DWORD),
                ("base_priority", wintypes.LONG),
                ("priority_delta", wintypes.LONG),
                ("flags", wintypes.DWORD),
            ]

        if kernel32 is None:
            win_dll = ctypes.__dict__["WinDLL"]
            kernel32 = win_dll("kernel32")
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry)]
        kernel32.Thread32First.restype = wintypes.BOOL
        kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry)]
        kernel32.Thread32Next.restype = wintypes.BOOL
        kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenThread.restype = wintypes.HANDLE
        kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel32.ResumeThread.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32 = kernel32
        self._thread_entry_type = ThreadEntry
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(int(kernel32.GetLastError()), "CreateJobObjectW failed")
        self._handle: Any | None = handle
        limits = ExtendedLimitInformation()
        limits.basic_limit_information.limit_flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            self.close()
            raise OSError(int(kernel32.GetLastError()), "SetInformationJobObject failed")

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        if self._handle is None:
            raise RuntimeError("Windows Job Object is closed")
        process_handle = getattr(process, "_handle", None)
        if process_handle is None or not self._kernel32.AssignProcessToJobObject(
            self._handle,
            process_handle,
        ):
            raise OSError(int(self._kernel32.GetLastError()), "AssignProcessToJobObject failed")

    def resume(self, process: subprocess.Popen[bytes]) -> None:
        """Resume the primary thread of a process created with CREATE_SUSPENDED."""
        snapshot = self._kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise OSError(int(self._kernel32.GetLastError()), "thread snapshot failed")
        thread_handle: Any | None = None
        try:
            entry = self._thread_entry_type()
            entry.size = ctypes.sizeof(entry)
            if not self._kernel32.Thread32First(snapshot, ctypes.byref(entry)):
                raise OSError(int(self._kernel32.GetLastError()), "thread enumeration failed")
            while True:
                if entry.owner_process_id == process.pid:
                    thread_handle = self._kernel32.OpenThread(
                        _THREAD_SUSPEND_RESUME,
                        False,
                        entry.thread_id,
                    )
                    if not thread_handle:
                        raise OSError(int(self._kernel32.GetLastError()), "OpenThread failed")
                    break
                if not self._kernel32.Thread32Next(snapshot, ctypes.byref(entry)):
                    raise OSError(0, f"no thread found for suspended process {process.pid}")

            if self._kernel32.ResumeThread(thread_handle) == _INVALID_DWORD:
                raise OSError(int(self._kernel32.GetLastError()), "ResumeThread failed")
        finally:
            if thread_handle is not None:
                self._kernel32.CloseHandle(thread_handle)
            self._kernel32.CloseHandle(snapshot)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            self._kernel32.CloseHandle(handle)


@dataclass(slots=True, frozen=True)
class Bubblewrap:
    path: str
    pid_unshare: str | None = None
    # Whether ``--perms`` can set a tmpfs mode (bubblewrap 0.5+).
    tmpfs_modes: bool = False


# Cached probe of this host: a ``Bubblewrap`` launch mode, or the failure reason
# when none works.
_bwrap_usable: Bubblewrap | str | None = None


def usable_bwrap() -> Bubblewrap | None:
    """A working bubblewrap launch mode for this host, if one exists."""
    global _bwrap_usable
    if isinstance(_bwrap_usable, Bubblewrap):
        return _bwrap_usable
    if isinstance(_bwrap_usable, str):
        return None

    path = shutil.which("bwrap")
    if path is None:
        return None
    probe_binary = shutil.which("true")
    if probe_binary is None:
        return None

    direct = Bubblewrap(path)
    launches = [
        (
            direct,
            [
                path,
                "--unshare-user",
                "--unshare-pid",
                "--ro-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                "--",
                probe_binary,
            ],
        )
    ]
    if unshare := shutil.which("unshare"):
        staged = Bubblewrap(path, pid_unshare=unshare)
        launches.append(
            (
                staged,
                [
                    unshare,
                    "--kill-child=KILL",
                    "--pid",
                    "--mount-proc",
                    path,
                    "--unshare-user",
                    "--ro-bind",
                    "/",
                    "/",
                    "--",
                    probe_binary,
                ],
            )
        )

    failures: list[str] = []
    for launch, argv in launches:
        mode = "staged" if launch.pid_unshare else "direct"
        try:
            probe = subprocess.run(
                argv,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if probe.returncode == 0:
                separator = argv.index("--")
                mode_probe = [*argv[:separator], "--perms", "1777", "--tmpfs", _SANDBOX_TMP]
                modes = subprocess.run(
                    [*mode_probe, *argv[separator:]],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                _bwrap_usable = replace(launch, tmpfs_modes=modes.returncode == 0)
                if not _bwrap_usable.tmpfs_modes:
                    LOGGER.warning(
                        "bwrap cannot set tmpfs modes (bubblewrap 0.5+ is required); "
                        "the /tmp of commands the environment runs is not writable by "
                        "unprivileged users."
                    )
                return _bwrap_usable
            detail = probe.stderr.decode("utf-8", "replace").strip()[:120]
            failures.append(f"{mode} exited with code {probe.returncode}: {detail}")
        except (OSError, subprocess.SubprocessError) as exc:
            failures.append(f"{mode}: {type(exc).__name__}: {str(exc)[:120]}")

    _bwrap_usable = "; ".join(failures)
    LOGGER.warning(
        "bwrap is installed but cannot sandbox here (%s); sessions will run WITHOUT isolation.",
        _bwrap_usable,
    )
    return None


_warned_no_bwrap = False


def _is_root() -> bool:
    return sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() == 0


MountKind = Literal["ro", "rw", "tmpfs", "symlink", "proc", "dev"]


class _MountFlags(NamedTuple):
    flag: str
    # The flag that skips a missing source, for kinds that have one.
    optional_flag: str | None
    takes_source: bool


_MOUNT_FLAGS: dict[MountKind, _MountFlags] = {
    "ro": _MountFlags("--ro-bind", "--ro-bind-try", takes_source=True),
    "rw": _MountFlags("--bind", "--bind-try", takes_source=True),
    "symlink": _MountFlags("--symlink", None, takes_source=True),
    "tmpfs": _MountFlags("--tmpfs", None, takes_source=False),
    "proc": _MountFlags("--proc", None, takes_source=False),
    "dev": _MountFlags("--dev", None, takes_source=False),
}


@dataclass(slots=True, frozen=True)
class Mount:
    """One bubblewrap mount in the workspace sandbox; an ``optional`` bind skips missing sources."""

    kind: MountKind
    src: str = ""
    dst: str = ""
    optional: bool = False
    # Permission bits for a ``tmpfs`` mount, applied where bwrap supports ``--perms``.
    mode: int | None = None

    def to_bwrap_args(self, *, bind_devices: bool = False, tmpfs_modes: bool = False) -> list[str]:
        if self.kind == "dev" and bind_devices:
            return ["--dev-bind", "/dev", self.dst]
        if self.kind == "tmpfs" and self.mode is not None and tmpfs_modes:
            return ["--perms", f"{self.mode:04o}", "--tmpfs", self.dst]
        flags = _MOUNT_FLAGS[self.kind]
        flag = flags.optional_flag if (self.optional and flags.optional_flag) else flags.flag
        return [flag, self.src, self.dst] if flags.takes_source else [flag, self.dst]


# Slim distros merge ``/lib`` into ``/usr/lib`` with symlinks; the sandbox mirrors them.
DEFAULT_SYSTEM_MOUNTS: tuple[Mount, ...] = (
    Mount("ro", src="/usr", dst="/usr"),
    Mount("ro", src="/etc", dst="/etc"),
    Mount("symlink", src="usr/lib", dst="/lib"),
    Mount("symlink", src="usr/lib64", dst="/lib64"),
    Mount("symlink", src="usr/bin", dst="/bin"),
    Mount("symlink", src="usr/sbin", dst="/sbin"),
    Mount("proc", dst="/proc"),
    Mount("dev", dst="/dev"),
    # World-writable like a host /tmp, so unprivileged sessions get scratch space.
    Mount("tmpfs", dst=_SANDBOX_TMP, mode=0o1777),
)


_DEFAULT_USER = "agent"

SOLUTION_ROOT = "/solution"
_SOLUTION_ROOT_PRESENT = 10

# What the sandbox runs so it stays alive between sessions. It must outlast
# every rollout without waking (a sandbox is discarded, never expired) and
# come from the task's own image, since the serving venv is masked inside.
# bwrap's reaper is pid 1 above it, so processes the agent orphans are reaped
# rather than accumulating for the life of the sandbox.
#
# The line it prints first is the readiness signal, and it has to come from
# in here: bwrap reports the child pid before that child has finished
# building its mount namespace, so a session joining on the strength of the
# pid alone can land in a root that is still half-assembled. The payload runs
# only once setup is done, so its own output is the proof.
_SANDBOX_HOLDER = ["sh", "-c", "echo ready; exec sleep 2147483647"]
_SANDBOX_READY = b"ready\n"


def _without_harness_config(environ: Mapping[str, str]) -> dict[str, str]:
    """The serving process's environment, minus HUD's own configuration.

    A session runs in the *task's* environment, not the harness's. HUD's
    variables reaching it are a credential leak where they hold an API key,
    and a tell everywhere else: an agent that finds ``HUD_`` anything in its
    environment knows exactly what is running it. Variables the task or the
    caller declare are layered on afterwards and are unaffected — this drops
    only what the serving process happened to be configured with.
    """
    return {key: value for key, value in environ.items() if not key.startswith("HUD_")}


def _env_argv(env: Mapping[str, str]) -> list[str]:
    """``env -i`` and its assignments: an exact environment for what follows.

    Understood by every bubblewrap, unlike ``--clearenv``, which 0.4 lacks.
    """
    env_bin = shutil.which("env") or "/usr/bin/env"
    return [env_bin, "-i", *(f"{k}={v}" for k, v in env.items())]


def _open_pty(process: asyncssh.SSHServerProcess[bytes]) -> tuple[int, int]:
    """A terminal pair sized to what the client asked for: (master, slave)."""
    master_fd, slave_fd = pty.openpty()
    _set_winsize(slave_fd, *process.get_terminal_size())
    return master_fd, slave_fd


def _set_winsize(fd: int, width: int, height: int, pixwidth: int, pixheight: int) -> None:
    """Tell the terminal how big it is.

    Full-screen programs lay out against this and never re-measure, so a stale
    size leaves them drawing to the wrong shape for the rest of the session.
    """
    with contextlib.suppress(OSError):
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, pixwidth, pixheight))


def _ctty_argv() -> list[str]:
    """Claim the session's terminal as its *controlling* terminal.

    tty file descriptors alone are not a terminal session: ``/dev/tty`` cannot
    be opened, and job control has no foreground process group to signal. Run
    inside the sandbox, ``setsid`` is not a process-group leader there and so
    execs in place. Spawned directly (no sandbox), it *is* already a leader
    and must fork — ``--wait`` keeps the parent alive relaying the payload's
    exit status, or the session would end the instant the fork returns.
    Where the binary is absent (macOS ships none) the session still gets a
    working tty, only without a ctty.
    """
    setsid = shutil.which("setsid")
    return [setsid, "--wait", "-c"] if setsid else []


async def _pty_streams(master_fd: int) -> tuple[asyncio.StreamWriter, ProcessOutput]:
    """Async input and bounded output capture for a terminal."""
    loop = asyncio.get_running_loop()
    output = ProcessOutput(master_fd)
    await output.start()
    transport, protocol = await loop.connect_write_pipe(
        asyncio.streams.FlowControlMixin, os.fdopen(os.dup(master_fd), "wb", 0)
    )
    return asyncio.StreamWriter(transport, protocol, None, loop), output


def _payload_argv(
    command: str | list[str] | None, env: Mapping[str, str], *, ctty: bool = False
) -> list[str]:
    """The session itself: a login shell (or an exact argv) under ``env``."""
    argv = [*(_ctty_argv() if ctty else []), *_env_argv(env)]
    if isinstance(command, str):
        return [*argv, "bash", "-lc", command]
    if command is None:
        return [*argv, "bash", "-l"]
    return argv + command


class Workspace:
    """A directory served over bubblewrap-isolated SSH as an ``ssh/2`` capability.

    ``env.workspace(root)`` attaches one to an ``Environment``, which starts it and
    publishes the capability when the env serves. Construction writes nothing:
    keys, sockets and the root directory are created on first use. Drive it
    directly with ``start()``, ``capability()`` and ``stop()`` to publish the
    capability yourself.

    When the server runs as root on Linux, ``shell_uid`` and ``shell_gid`` drop
    agent sessions to that identity: the privilege wall for hosts where bwrap
    is unavailable and the env process holds secrets the agent must not read. Off
    root they do nothing; as root on another platform, ``start`` refuses. Unless
    ``hand_over_root`` is false, only the root directory itself is handed to that
    uid; content staged in the image is the author's to chown.
    """

    def __init__(
        self,
        root: Path | str,
        *,
        mounts: Sequence[Mount] = (),
        network: bool = False,
        allowed_hosts: Collection[str] | None = None,
        peers: Sequence[Peer] = (),
        local_aliases: Collection[str] = (),
        ports: Collection[int] = (),
        env: Mapping[str, str] | None = None,
        system_mounts: Sequence[Mount] | None = None,
        guest_path: str = "/workspace",
        host: str = "127.0.0.1",
        port: int = 0,
        user: str = _DEFAULT_USER,
        host_key_path: Path | None = None,
        authorized_client_keys: list[Path] | None = None,
        track_files: bool = False,
        shell_uid: int | None = None,
        shell_gid: int | None = None,
        require_isolation: bool = False,
        credentials_dir: Path | str | None = None,
        hosts_path: Path | str | None = None,
        hand_over_root: bool = True,
    ) -> None:
        for name, value in (
            ("host_key_path", host_key_path),
            ("authorized_client_keys", authorized_client_keys),
        ):
            if value is not None:
                warn_deprecated(
                    f"`Workspace({name}=...)`",
                    "the workspace generates its keys in `credentials_dir`",
                )
        self.root: Path = Path(root).resolve()
        self._cred_dir: Path | None = None
        self._configured_cred_dir = Path(credentials_dir) if credentials_dir else None
        self._configured_hosts_path = Path(hosts_path) if hosts_path else None

        # Path the root is mounted at inside the sandbox (and the default cwd).
        # Defaults to /workspace; set to the root's real path for callers that
        # need in-/out-of-sandbox paths to match (e.g. Harbor challenge dirs).
        self._guest_path = guest_path

        self.mounts: tuple[Mount, ...] = tuple(mounts)
        self.network = network
        # Which hosts a session may reach. ``None`` leaves the network as the
        # host's — sessions share it, and so can reach whatever else is
        # listening there, the control channel included. A set (``{ANY_HOST}``
        # for everything) gives the workspace its own network namespace whose
        # only route out is the policy: nothing else on the host is
        # addressable from inside, and no session can reach a host the task
        # did not declare.
        self.allowed_hosts = None if allowed_hosts is None else frozenset(allowed_hosts)
        # Host services the workspace may reach, each at the address the
        # task expects. A workspace with a network of its own cannot address
        # the host at all, so anything the environment itself runs — a
        # database the task depends on, an API it is meant to call — has to be
        # named here to exist for it. Nothing to do where sessions share the
        # host's network: the services are already at those addresses.
        self.peers: tuple[Peer, ...] = tuple(peers)
        self._process_connections: dict[str, Peer] = {}
        self.local_aliases = frozenset(local_aliases)
        self.ports = frozenset(ports)
        self._egress: Egress | None = None
        # The workspace's own /etc/hosts (the host's, plus its peers),
        # materialized alongside the session keys when there is one to write.
        self._hosts_path: Path | None = None
        self.env: dict[str, str] = dict(env or {})
        self._system_mounts: tuple[Mount, ...] = tuple(
            system_mounts if system_mounts is not None else DEFAULT_SYSTEM_MOUNTS,
        )
        self._bwrap = usable_bwrap()
        # Without bwrap there is no `/workspace` mount — the sandbox *is* the real
        # directory, so address it by its real path. Otherwise `cd /workspace`
        # lands in a phantom dir and the editor/bash disagree on where files are.
        # Only override the default; respect an explicit guest_path.
        if self._bwrap is None and guest_path == "/workspace":
            self._guest_path = self.root.as_posix()
        self._ssh_host = host
        self._ssh_port = port
        self._ssh_user = user
        self._shell_uid = shell_uid
        self._shell_gid = shell_gid
        # Whether the root is chowned to the shell identity at start. Off where the
        # image staged it already: whose it is, is the image's statement.
        self._hand_over_root = hand_over_root
        self._require_isolation = require_isolation
        self._ssh_host_key_path = host_key_path
        self._ssh_authorized_client_keys = list(authorized_client_keys or [])
        self._acceptor: asyncssh.SSHAcceptor | None = None
        self._client_key_path: Path | None = None
        self._host_key: asyncssh.SSHKey | None = None
        self._host_pubkey_str: str | None = None
        self._authorized_keys_path: Path | None = None
        self._sock: socket.socket | None = None
        self._bound_host: str | None = None
        self._bound_port: int | None = None
        # File tracking: an observation-only filetracking/1 server over the same
        # root. Materialized at start() when enabled.
        self._track_files = track_files
        self._file_tracker: FileTracker | None = None
        self._ft_server: asyncio.Server | None = None
        self._ft_host: str | None = None
        self._ft_port: int | None = None
        # The sandbox sessions run in, spawned on first use and held until
        # discard_sandbox(). Its namespaces are what makes a process the agent
        # backgrounds outlive the command that started it.
        self._sandbox: asyncio.subprocess.Process | None = None
        self._sandbox_init: int | None = None
        self._namespace: NamespaceHost | None = None
        self._bridge: NamespaceProcess | None = None
        # The ``(host, port)`` addresses the bridge listens on.
        self._listening: set[tuple[str, int]] = set()
        # Sessions start concurrently (an agent can issue parallel tool calls),
        # and two that each started a sandbox would not share one.
        self._sandbox_lock = asyncio.Lock()
        self._solution_claimed = False
        # The bridge has one fixed visitor route, so its socket and policy have
        # one owner for the full lifetime of each visiting command.
        self._visitor_lock = asyncio.Lock()

    @contextlib.asynccontextmanager
    async def visiting(self, allowed: Collection[str] | None) -> AsyncGenerator[dict[str, str]]:
        """A way out for a process joining this network without being a session.

        Yields the proxy variables it should run under. A visitor is behind the
        same boundary as a session — it is in the same namespace — but it is
        not the party the sessions' policy was written about: a grader reaching
        a service the agent started answers to what *it* was allowed, not to
        what the agent was. Sharing the sessions' way out instead holds it to
        the agent's allowlist, which for a grader that installs its own tooling
        first means it fails before it asserts anything.

        Open only for as long as the visitor runs, and on a port of its own.
        The agent's sessions share this network, so a second and more permissive
        way out that stood open would be one the agent could simply take.
        """
        if await self.sandbox_pid() is None or not self.owns_netns:
            yield {}
            return
        if allowed is None or frozenset(allowed) == self.allowed_hosts:
            yield self._egress.environment() if self._egress is not None else {}
            return
        if not allowed:
            yield {}
            return
        async with self._visitor_lock:
            token = secrets.token_urlsafe(32)
            egress = Egress(self._credentials_dir() / "visitor", allowed, token=token)
            egress.start()
            try:
                # The peers are the workspace's, bound by its own bridge: a visitor
                # reaches them at those addresses, so they stay out of its proxy.
                yield proxy_environment(
                    VISITOR_PORT,
                    self.addresses,
                    local_aliases=self.local_aliases,
                    token=token,
                )
            finally:
                egress.stop()

    @property
    def owns_netns(self) -> bool:
        """Whether the workspace has a network of its own.

        True when the task severed the network, and true when it declared what
        may be reached — a policy needs somewhere to apply. False leaves
        sessions on the host's network, where they can address whatever
        else is listening on it.
        """
        return not self.network or self.allowed_hosts is not None

    async def add_peer(self, peer: Peer, *, first: bool = False) -> None:
        """Add a host service, to a running sandbox too.

        Its address answers and its name resolves before this returns, and every
        other peer keeps the address it was bound at.
        """
        async with self._sandbox_lock:
            if self._egress is not None:
                host, port, path = self._egress.add_peer(peer)
                if (host, port) not in self._listening:
                    try:
                        await self._route_out(json.dumps([[host, port, path]]).encode() + b"\n")
                    except BaseException:
                        self._egress.remove_peer(peer)
                        raise
            self.peers = (peer, *self.peers) if first else (*self.peers, peer)
            if self._hosts_path is not None:
                self._hosts_path = self._write_hosts()

    def remove_peer(self, peer: Peer) -> None:
        """Remove a host service, from a running sandbox too.

        Its name stops resolving and its address stops answering, while every other
        peer keeps the address it was bound at.
        """
        self.peers = tuple(candidate for candidate in self.peers if candidate != peer)
        if self._egress is not None and peer in self._egress.peers:
            self._egress.remove_peer(peer)
        if self._hosts_path is not None:
            self._hosts_path = self._write_hosts()

    @property
    def addresses(self) -> Mapping[str, str]:
        """The loopback address each peer name answers on inside the workspace.

        That is where the running sandbox's bridge bound it, or where the next
        sandbox will.
        """
        if self._egress is not None:
            return self._egress.addresses
        return bind_addresses(self.peers, reserved_ports=self.ports)

    @property
    def supports_process_connections(self) -> bool:
        return (
            self.bwrap_available
            and self.owns_netns
            and _process_guard_interpreter() is not None
            and process_connections_supported()
        )

    def add_process_connection(self, name: str, peer: Peer) -> None:
        if name in self._process_connections:
            raise RuntimeError(f"process connection {name!r} was already bound")
        if peer not in self.peers:
            raise RuntimeError("process connection peer must be installed first")
        self._process_connections[name] = peer

    def remove_process_connection(self, name: str, peer: Peer) -> None:
        if self._process_connections.get(name) != peer:
            raise RuntimeError(f"process connection {name!r} is not bound to that peer")
        del self._process_connections[name]

    def _shell_identity(self) -> tuple[int, int] | None:
        """The (uid, gid) agent sessions drop to, if they drop at all.

        Only when serving as root on Linux: off root the option is a
        documented no-op.
        """
        if self._shell_uid is None or not _is_root() or sys.platform != "linux":
            return None
        return self._shell_uid, self._shell_uid if self._shell_gid is None else self._shell_gid

    def _prepare_runtime(self) -> None:
        """Materialize filesystem credentials and bind the SSH socket."""
        if self._sock is not None:
            return
        if self._shell_uid is not None and _is_root() and self._shell_identity() is None:
            # Fail closed: serving as root while unable to drop would run every
            # agent shell as root, exactly what shell_uid exists to prevent.
            raise RuntimeError(
                "shell_uid is set and the server is root, but privileges can only be "
                "dropped on Linux. Refusing to serve agent shells as root."
            )
        if self._bwrap is None and sys.platform != "win32" and shutil.which("bwrap") is None:
            # Once per process: repeating this for every Workspace is noise, and
            # on macOS (no bubblewrap exists) it is an expected state. The
            # present-but-unusable case is diagnosed by usable_bwrap itself.
            global _warned_no_bwrap
            if not _warned_no_bwrap:
                _warned_no_bwrap = True
                log = LOGGER.warning if sys.platform == "linux" else LOGGER.info
                log(
                    "bwrap not on PATH; SSH sessions will run WITHOUT isolation. "
                    "Install bubblewrap, or run inside a Linux container that has it.",
                )
        self.root.mkdir(parents=True, exist_ok=True)
        if (identity := self._shell_identity()) is not None and self._hand_over_root:
            # The root only, never recursively: this runs before the control port
            # binds, and walking a baked tree (node_modules, a venv, a dataset) can
            # push the bind past the readiness probe. Pre-staged content is chowned
            # at build time (``COPY --chown``) or in task setup.
            os.lchown(self.root, *identity)
        self._host_key, self._host_pubkey_str = self._load_or_generate_host_key()
        self._authorized_keys_path = self._ensure_authorized_keys_file()
        if self.owns_netns and self._bwrap is not None:
            self._hosts_path = self._write_hosts()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self._ssh_host, self._ssh_port))
        self._sock.listen(128)
        self._bound_host, self._bound_port = self._sock.getsockname()[:2]
        LOGGER.info(
            "Workspace SSH bound on %s as user %r (client key: %s)",
            self.ssh_url,
            self._ssh_user,
            self._client_key_path,
        )

    async def start(self) -> None:
        """Ensure the SSH accept loop is running. Idempotent.

        Returns only after every published workspace service is accepting clients.
        """
        if self._require_isolation and self._bwrap is None:
            detail = f" Probe failures: {_bwrap_usable}" if isinstance(_bwrap_usable, str) else ""
            raise RuntimeError(
                "isolation was required but bwrap cannot sandbox here: it needs "
                "bubblewrap installed, unprivileged user namespaces, and a container "
                f"that is not emulated.{detail}"
            )
        try:
            self._prepare_runtime()
            if self._acceptor is None:
                assert self._sock is not None
                assert self._host_key is not None
                assert self._authorized_keys_path is not None
                self._acceptor = await asyncssh.listen(
                    sock=self._sock,
                    server_host_keys=[self._host_key],
                    authorized_client_keys=str(self._authorized_keys_path),
                    process_factory=self._handle_process,
                    line_editor=False,
                    keepalive_interval=30,
                    encoding=None,
                )
            if self._track_files and self._ft_server is None:
                await self._start_file_tracking()
        except BaseException:
            await self.stop()
            raise

    async def _start_file_tracking(self) -> None:
        """Take the baseline snapshot and bind the filetracking/1 server."""
        tracker = FileTracker(self.root)
        # The baseline walk is CPU-bound; keep it off the event loop.
        await asyncio.get_running_loop().run_in_executor(None, tracker.take_baseline)
        self._file_tracker = tracker
        self._ft_server = await serve_file_tracking(tracker, host=self._ssh_host)
        self._ft_host, self._ft_port = self._ft_server.sockets[0].getsockname()[:2]

    async def stop(self) -> None:
        """Stop accepting SSH sessions and release the socket.

        Credentials stay on disk; a later ``start`` re-binds (fresh port
        unless one was pinned) and reuses them.
        """
        await self.discard_sandbox()
        if self._ft_server is not None:
            self._ft_server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._ft_server.wait_closed(), 5.0)
            self._ft_server = None
            self._ft_host = self._ft_port = None
            self._file_tracker = None
        if self._acceptor is not None:
            self._acceptor.close()
            # close() initiates shutdown; wait_closed() can hang on Windows when a
            # client connection lingers, so bound it rather than block teardown.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._acceptor.wait_closed(), 5.0)
            self._acceptor = None
        elif self._sock is not None:
            self._sock.close()
        self._sock = None
        self._bound_host = None
        self._bound_port = None
        if self._hosts_path is not None:
            with contextlib.suppress(FileNotFoundError):
                self._hosts_path.unlink()
            self._hosts_path = None
        if self._cred_dir is not None:
            shutil.rmtree(self._cred_dir, ignore_errors=True)
            self._cred_dir = None

    @property
    def ssh_url(self) -> str:
        """``ssh://host:port`` — prepared lazily on first access."""
        self._prepare_runtime()
        assert self._bound_host is not None
        assert self._bound_port is not None
        return f"ssh://{self._bound_host}:{self._bound_port}"

    @property
    def ssh_host_pubkey(self) -> str:
        """OpenSSH-format public host key (for harness ``known_hosts``)."""
        self._prepare_runtime()
        assert self._host_pubkey_str is not None
        return self._host_pubkey_str

    @property
    def ssh_client_key_path(self) -> Path | None:
        """Ephemeral client private key path (None if external keys supplied)."""
        self._prepare_runtime()
        return self._client_key_path

    @property
    def ssh_user(self) -> str:
        return self._ssh_user

    def capability(self, name: str = "shell") -> Capability:
        """The concrete ``ssh`` capability — materializes keys + bind.

        Carries the managed client key's *content*, so the binding
        authenticates from anywhere the daemon is reachable — including a
        client on the other side of a container boundary.
        """
        key_path = self.ssh_client_key_path
        return Capability.ssh(
            name=name,
            url=self.ssh_url,
            user=self.ssh_user,
            host_pubkey=self.ssh_host_pubkey,
            client_key=key_path.read_text() if key_path else None,
            client_key_path=key_path,
            cwd=self._guest_path,
            isolation="bwrap" if self.bwrap_available else "none",
            process_connections=self.supports_process_connections,
        )

    @property
    def tracks_files(self) -> bool:
        """Whether this workspace serves a ``filetracking/1`` capability."""
        return self._track_files

    def file_tracking_capability(self, name: str = "filetracking") -> Capability:
        """The concrete ``filetracking/1`` capability (requires ``track_files=True``)."""
        warn_outside_hud(
            "`Workspace.file_tracking_capability`",
            "it has no replacement; the workspace's own capability declares file tracking there",
        )
        if self._ft_host is None or self._ft_port is None:
            raise RuntimeError("file tracking not started; call start() with track_files=True")
        return Capability(
            name=name,
            protocol="filetracking/1",
            url=f"tcp://{self._ft_host}:{self._ft_port}",
            params={"root": self.root.as_posix(), "setup_diff": True},
        )

    async def run(
        self,
        command: list[str],
        *,
        isolated: bool = False,
        mounts: Sequence[Mount] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        identity: int | tuple[int, int] | Literal["workspace"] | None = "workspace",
        inherit_workspace_env: bool = True,
        allowed_hosts: Collection[str] | None = (),
        no_new_privs: bool = True,
        max_wait: float | None = None,
        scope: Literal["session", "environment"] = "session",
        writable_hosts: bool = False,
    ) -> ProcessResult:
        """Run a captured command against this workspace.

        The command gets a fresh mount namespace over the same filesystem and
        joins the persistent sandbox's PID and network namespaces, so it can
        observe agent processes and reach services the agent started. The
        trusted namespace host remains outside the agent-visible PID namespace.
        ``allowed_hosts`` opens an authenticated egress policy only for the
        command's lifetime. ``isolated=True`` gives it a fresh no-network
        namespace instead. ``mounts`` can replace the session's mounts where
        an operation is allowed to see paths hidden from sessions.
        ``writable_hosts`` gives a trusted command a private, disposable copy
        of the workspace's hosts file.
        """
        bwrap = self._bwrap
        if bwrap is None:
            raise RuntimeError("workspace commands require bwrap")
        if isolated and writable_hosts:
            raise ValueError("writable hosts require the workspace network")
        process_env = dict(env or {})
        if not isolated:
            writable_hosts_path: Path | None = None
            hosts_dir: Path | None = None
            try:
                if writable_hosts:
                    hosts_dir = Path(
                        tempfile.mkdtemp(
                            prefix="hosts-",
                            dir=self._credentials_dir().parent,
                        )
                    )
                    hosts_dir.chmod(0o711)
                    writable_hosts_path = hosts_dir / "hosts"
                    shutil.copyfile(self._hosts_path or Path("/etc/hosts"), writable_hosts_path)
                    writable_hosts_path.chmod(0o644)
                command_mounts = self.mounts if mounts is None else mounts
                if writable_hosts_path is not None:
                    command_mounts = [
                        *command_mounts,
                        Mount("rw", src=str(writable_hosts_path), dst="/etc/hosts"),
                    ]
                async with self.visiting(allowed_hosts) as visitor_env:
                    process_env.update(visitor_env)
                    process = await self.launch(
                        command,
                        mounts=command_mounts,
                        env=process_env,
                        cwd=cwd,
                        identity=identity,
                        inherit_workspace_env=inherit_workspace_env,
                        no_new_privs=no_new_privs,
                        scope=scope,
                    )
                    return await process.complete(max_wait=max_wait)
            finally:
                if hosts_dir is not None:
                    with contextlib.suppress(FileNotFoundError):
                        shutil.rmtree(hosts_dir)

        if allowed_hosts:
            raise ValueError("an isolated workspace command has no network")

        view, view_fds = await hold_view(
            self._view_argv(
                cwd=cwd, network=False, mount_hosts=False, isolate_processes=False, mounts=mounts
            ),
            ["user", "mnt", "net", "cwd"],
            bwrap=bwrap.path,
            map_identities=True,
        )
        try:
            process = await create_process_group_exec(
                *entry_argv(
                    _payload_argv(
                        command,
                        self._command_env(process_env, inherit_workspace_env=inherit_workspace_env),
                    ),
                    into=view,
                    privileges=self._privileges(identity, no_new_privs=no_new_privs),
                ),
                cwd=self.root,
                env={**os.environ, **process_env},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                pass_fds=view_fds,
            )
        finally:
            for descriptor in view_fds:
                os.close(descriptor)
        return await process.complete(max_wait=max_wait)

    async def launch(
        self,
        command: list[str],
        *,
        mounts: Sequence[Mount] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        identity: int | tuple[int, int] | Literal["workspace"] | None = "workspace",
        inherit_workspace_env: bool = True,
        no_new_privs: bool = True,
        persistent: bool = False,
        scope: Literal["session", "environment"] = "session",
    ) -> NamespaceProcess:
        """Launch a process in the workspace network and selected process scope."""
        if await self.sandbox_pid() is None:
            raise RuntimeError("workspace commands require a live sandbox")
        assert self._namespace is not None
        process_env = dict(env or {})
        return await self._namespace.spawn(
            _payload_argv(
                command,
                self._command_env(process_env, inherit_workspace_env=inherit_workspace_env),
            ),
            cwd=self.root,
            env={**os.environ, **process_env},
            mount_view=self._view_argv(
                cwd=cwd,
                network=True,
                isolate_processes=False,
                isolate_users=False,
                bind_devices=True,
                mounts=mounts,
            ),
            persistent=persistent,
            scope=scope,
            privileges=self._privileges(identity, no_new_privs=no_new_privs),
        )

    async def claim_solution_dir(self) -> bool:
        """Create an empty ``SOLUTION_ROOT`` in the sessions' sandbox, owned by the shell identity.

        For one oracle run at a time, which stages its solution there as the agent user;
        ``release_solution_dir`` removes it. False, changing nothing, where sessions run
        unsandboxed or the sandbox already has the path, which stays as the environment
        made it.
        """
        if self._solution_claimed:
            raise RuntimeError(
                f"another oracle run on this workspace is using {SOLUTION_ROOT}; "
                "run oracle tasks on separate environments"
            )
        if await self.sandbox_pid() is None:
            return False
        path = shlex.quote(SOLUTION_ROOT)
        script = f"if [ -e {path} ] || [ -L {path} ]; then exit {_SOLUTION_ROOT_PRESENT}; fi; "
        script += f"mkdir {path}"
        if (identity := self._shell_identity()) is not None:
            script += f" && chown {identity[0]}:{identity[1]} {path}"
        result = await self._run_in_sessions_view(script)
        if result.returncode == _SOLUTION_ROOT_PRESENT:
            return False
        if result.returncode != 0:
            raise RuntimeError(
                f"cannot create {SOLUTION_ROOT} in the workspace sandbox for the oracle: "
                f"{result.stderr.decode('utf-8', 'replace').strip()}"
            )
        self._solution_claimed = True
        return True

    async def release_solution_dir(self) -> None:
        """Remove the ``SOLUTION_ROOT`` that ``claim_solution_dir`` created, and free the claim."""
        try:
            result = await self._run_in_sessions_view(f"rm -rf {shlex.quote(SOLUTION_ROOT)}")
            if result.returncode != 0:
                raise RuntimeError(
                    f"cannot remove the oracle's {SOLUTION_ROOT} from the workspace sandbox: "
                    f"{result.stderr.decode('utf-8', 'replace').strip()}"
                )
        finally:
            self._solution_claimed = False

    async def _run_in_sessions_view(self, script: str) -> ProcessResult:
        """Run ``script`` as the server's identity in the mount view agent sessions share."""
        if await self.sandbox_pid() is None:
            raise RuntimeError("workspace commands require a live sandbox")
        assert self._namespace is not None
        path = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")}
        process = await self._namespace.spawn(
            _payload_argv(["sh", "-c", script], path),
            cwd=self.root,
            env=path,
            mount_view="workspace",
            privileges=Privileges(),
        )
        return await process.complete()

    @property
    def bwrap_available(self) -> bool:
        return self._bwrap is not None

    def _view_argv(
        self,
        *,
        cwd: str | None = None,
        network: bool | None = None,
        mount_hosts: bool = True,
        isolate_processes: bool = True,
        isolate_users: bool = True,
        bind_devices: bool | None = None,
        mounts: Sequence[Mount] | None = None,
        session: bool = False,
    ) -> list[str]:
        """Argv for a bwrap that builds a view and holds it with ``_SANDBOX_HOLDER``.

        Nothing else runs under bwrap: processes enter the view with
        ``entry_argv``. A ``session`` view mounts the sandbox's shared tmpfs
        directories in place of fresh tmpfs mounts, so every agent session sees
        one ``/tmp``; views for commands the environment runs keep fresh ones, so
        nothing an agent leaves there reaches them. Every option here is one
        bubblewrap 0.4 understands.
        """
        if self._bwrap is None:
            raise RuntimeError("bwrap not available on this host")
        target_cwd = cwd if cwd is not None else self._guest_path
        owns_netns = self.owns_netns if network is None else not network
        staged_pid = isolate_processes and self._bwrap.pid_unshare is not None
        argv: list[str] = [self._bwrap.path, "--die-with-parent"]
        if isolate_users:
            argv.append("--unshare-user-try")
        if isolate_processes:
            argv.extend(
                [
                    *(("--unshare-pid",) if not staged_pid else ()),
                    "--unshare-ipc",
                    "--unshare-uts",
                    "--unshare-cgroup-try",
                ]
            )
        if owns_netns:
            argv.append("--unshare-net")
        bind_host_devices = not isolate_users if bind_devices is None else bind_devices
        tmpfs_modes = self._bwrap.tmpfs_modes
        for mount in self._system_mounts:
            if session and mount.kind == "tmpfs":
                argv.extend(["--bind", str(self._shared_tmpfs(mount)), mount.dst])
                continue
            argv.extend(
                mount.to_bwrap_args(bind_devices=bind_host_devices, tmpfs_modes=tmpfs_modes)
            )
        # Implicit bind-mount parents are root-only in bubblewrap.
        argv.extend(["--dir", str(PurePosixPath(self._guest_path).parent)])
        argv.extend(["--bind", str(self.root), self._guest_path])
        selected_mounts = self.mounts if mounts is None else mounts
        for m in selected_mounts:
            argv.extend(m.to_bwrap_args(bind_devices=bind_host_devices, tmpfs_modes=tmpfs_modes))
        if (
            mount_hosts
            and self._hosts_path is not None
            and not any(mount.dst == "/etc/hosts" for mount in selected_mounts)
        ):
            # Last, so it survives whatever the caller mounted over /etc: a
            # peer the task can address by port but not by name is not at the
            # address the task expects.
            argv.extend(Mount("ro", src=str(self._hosts_path), dst="/etc/hosts").to_bwrap_args())
        argv.extend(["--chdir", target_cwd, "--", *_SANDBOX_HOLDER])
        if staged_pid:
            assert self._bwrap.pid_unshare is not None
            argv = [
                self._bwrap.pid_unshare,
                "--kill-child=KILL",
                "--pid",
                "--mount-proc",
                *argv,
            ]
        return argv

    def _command_env(
        self, env: Mapping[str, str] | None = None, *, inherit_workspace_env: bool = True
    ) -> dict[str, str]:
        """The environment a workspace command starts from.

        The serving process's minus ``HUD_`` variables, then the workspace's own
        unless ``inherit_workspace_env`` is false, then ``env``.
        """
        workspace_env = self.env if inherit_workspace_env else {}
        return {**_without_harness_config(os.environ), **workspace_env, **(env or {})}

    def _full_env(self, env: Mapping[str, str] | None = None) -> dict[str, str]:
        """The environment a session starts from, however it is placed.

        A session dropped to ``shell_uid`` starts from a minimal environment
        built from scratch; any other starts from a command's. Both carry the
        egress proxy, the workspace network's only route out.
        """
        proxy = self._egress.environment() if self._egress is not None else {}
        if self._shell_identity() is not None:
            base = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                # The server's HOME (/root) is unreadable by the dropped uid;
                # the workspace is the one directory guaranteed writable.
                "HOME": self._guest_path,
                "TERM": os.environ.get("TERM", "xterm"),
            }
            return {**base, **self.env, **proxy, **(env or {})}
        return self._command_env({**proxy, **(env or {})})

    def _privileges(
        self,
        identity: int | tuple[int, int] | Literal["workspace"] | None,
        *,
        no_new_privs: bool,
    ) -> Privileges:
        """What a sandboxed process gives up as it enters the sandbox.

        ``"workspace"`` is the shell identity, if sessions drop to one; another
        identity takes a root server unless it is the server's own.
        """
        if identity == "workspace":
            return Privileges(no_new_privs=no_new_privs, identity=self._shell_identity())
        if identity is None:
            return Privileges(no_new_privs=no_new_privs)
        requested = identity if isinstance(identity, tuple) else (identity, identity)
        if _is_root():
            return Privileges(no_new_privs=no_new_privs, identity=requested)
        if requested != (os.geteuid(), os.getegid()):
            raise RuntimeError("running a workspace command as another user requires a root server")
        return Privileges(no_new_privs=no_new_privs)

    async def sandbox_pid(self) -> int | None:
        """The live sandbox's init pid, starting one if none is running.

        ``None`` where bwrap cannot sandbox: sessions then run directly, and
        nothing persists between them beyond the files.
        """
        if self._bwrap is None:
            return None
        if (live := self._live_sandbox_pid()) is not None:
            return live
        async with self._sandbox_lock:
            # Another session may have started it while this one waited.
            if (live := self._live_sandbox_pid()) is not None:
                return live
            # A sandbox whose owner died leaves processes and state behind.
            await self.discard_sandbox()
            return await self._start_sandbox()

    def _live_sandbox_pid(self) -> int | None:
        if self._sandbox is None or self._sandbox.returncode is not None:
            return None
        assert self._sandbox_init is not None
        return self._sandbox_init

    async def _start_sandbox(self) -> int:
        """Start the trusted namespace owner and its agent-visible holder."""
        bwrap = self._bwrap
        assert bwrap is not None
        try:
            if self.owns_netns:
                self._egress = Egress(
                    self._credentials_dir(),
                    self.allowed_hosts or (),
                    self.peers,
                    local_aliases=self.local_aliases,
                    reserved_ports=self.ports,
                )
                self._egress.start()
            staged = bwrap.pid_unshare is not None
            self._create_shared_tmpfs()
            holder_argv = self._view_argv(
                network=True, isolate_users=staged, bind_devices=True, session=True
            )
            socket_path = self._credentials_dir() / "namespace.sock"
            host_argv = [
                sys.executable,
                str(Path(__file__).with_name("namespace.py")),
                str(socket_path),
                *(("--setup-loopback",) if self.owns_netns else ()),
                *(value for port in sorted(self.ports) for value in ("--port", str(port))),
            ]
            if self.owns_netns:
                host_argv = [unshare(), "--net", *host_argv]
            view_fds: list[int] = []
            if not staged:
                # Only the staged owner already holds the privilege to build the
                # sandbox; this one joins a user namespace of its own, as root.
                view, view_fds = await hold_view(
                    [
                        bwrap.path,
                        "--die-with-parent",
                        "--unshare-user-try",
                        "--bind",
                        "/",
                        "/",
                        "--dev-bind",
                        "/dev",
                        "/dev",
                        "--",
                        *_SANDBOX_HOLDER,
                    ],
                    ["user"],
                    bwrap=bwrap.path,
                    map_identities=True,
                )
                host_argv = entry_argv(host_argv, into=view)
            try:
                self._sandbox = await asyncio.create_subprocess_exec(
                    *host_argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=view_fds,
                )
            finally:
                for descriptor in view_fds:
                    os.close(descriptor)
            assert self._sandbox.stdin is not None and self._sandbox.stdout is not None
            self._sandbox.stdin.write(
                json.dumps(
                    {
                        "holder_argv": holder_argv,
                        "bwrap": bwrap.path,
                        "launcher_depth": 2 if staged else 0,
                        "map_identities": staged,
                    }
                ).encode()
                + b"\n"
            )
            await self._sandbox.stdin.drain()
            ready = await asyncio.wait_for(self._sandbox.stdout.readline(), 30.0)
            if not ready:
                raise RuntimeError(f"the sandbox never became ready: {await self._sandbox_error()}")
            pid = int(json.loads(ready)["holder_pid"])
            self._namespace = NamespaceHost(socket_path)
            await self._namespace.connect()
            for port in sorted(self.ports):
                await self._namespace.forward(port)
            if self._egress is not None:
                argv, config = self._egress.bridge_command(
                    visitor_socket=self._credentials_dir() / "visitor" / "egress.sock"
                )
                self._bridge = await self._namespace.spawn(
                    argv,
                    cwd=self.root,
                    env=dict(os.environ),
                    mount_view="host",
                    scope="environment",
                )
                await self._route_out(config)
            self._sandbox_init = pid
            return pid
        except BaseException:
            await self.discard_sandbox()
            raise

    async def _route_out(self, routes: bytes) -> None:
        """Have the bridge listen on ``routes``, one line of its stdin."""
        assert self._bridge is not None
        self._bridge.stdin.write(routes)
        await self._bridge.stdin.drain()
        reply = await asyncio.wait_for(self._bridge.stdout.readline(), 30.0)
        if reply != b"ready\n":
            detail = reply.decode(errors="replace").strip()
            if not detail:
                detail = (await self._bridge.stderr.read(2048)).decode(errors="replace").strip()
            raise RuntimeError(detail or "workspace bridge did not become ready")
        self._listening.update((host, port) for host, port, _path in json.loads(routes))

    async def _sandbox_error(self) -> str:
        """Whatever the sandbox said on the way down, for a failure message."""
        if self._sandbox is None or self._sandbox.stderr is None:
            return "no output"
        with contextlib.suppress(Exception):
            stderr = await asyncio.wait_for(self._sandbox.stderr.read(2048), 5.0)
            return stderr.decode(errors="replace").strip() or "no output"
        return "no output"

    async def discard_sandbox(self) -> None:
        """Tear the sandbox down, killing everything still running in it.

        The rollout boundary: one adapted image serves many rollouts, and a
        sandbox that outlives its own would hand the next agent the previous
        one's daemons. Killing the holder collapses the pid namespace, so
        every process the agent left behind goes with it — including ones it
        detached. A later session starts a fresh sandbox.
        """
        bridge, self._bridge = self._bridge, None
        self._listening = set()
        if bridge is not None:
            with contextlib.suppress(Exception):
                await bridge.terminate()
        namespace, self._namespace = self._namespace, None
        if namespace is not None:
            with contextlib.suppress(Exception):
                await namespace.close()
        if self._egress is not None:
            self._egress.stop()
            self._egress = None
        sandbox, self._sandbox, self._sandbox_init = self._sandbox, None, None
        if sandbox is not None and sandbox.returncode is None:
            sandbox.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(sandbox.wait(), 10.0)
        if self._cred_dir is not None:
            self._remove_shared_tmpfs()

    def _remove_shared_tmpfs(self) -> None:
        """Delete the sandbox's shared tmpfs directories, whatever modes the agent left.

        A rootless server owns what the sandbox wrote but cannot delete from a directory
        it may not write, so every directory is made owner-writable first. Only called
        once the sandbox's processes are gone, so nothing swaps a directory for a link.
        """
        root = self._credentials_dir() / "tmpfs"
        if not root.exists():
            return
        root.chmod(0o700)
        for directory, subdirectories, _ in os.walk(root):
            for name in subdirectories:
                path = Path(directory, name)
                if not path.is_symlink():
                    path.chmod(0o700)
        shutil.rmtree(root)

    def _shared_tmpfs(self, mount: Mount) -> Path:
        """The host directory backing ``mount`` in every session view of the sandbox."""
        return self._credentials_dir() / "tmpfs" / mount.dst.strip("/").replace("/", "-")

    def _create_shared_tmpfs(self) -> None:
        """Fresh, empty directories for the sandbox's tmpfs mounts, with their declared modes.

        A ``credentials_dir`` the caller configured can hold a previous process's.
        """
        self._remove_shared_tmpfs()
        for mount in self._system_mounts:
            if mount.kind == "tmpfs":
                directory = self._shared_tmpfs(mount)
                directory.mkdir(parents=True)
                directory.chmod(0o755 if mount.mode is None else mount.mode)

    async def terminate_sessions(self) -> None:
        """Terminate session-owned processes while preserving the workload."""
        if self._namespace is not None:
            await self._namespace.terminate_sessions()

    def _credentials_dir(self) -> Path:
        """The private directory holding the workspace's keys, outside the served root.

        The root is the agent's shell cwd and diff-tracking surface, so secrets
        don't belong in it. ``mkdtemp`` creates a fresh 0700 directory with an unpredictable name
        atomically, so a local user can't pre-place a symlink at the path to
        redirect the private keys the server writes here. A caller that masks
        part of the filesystem from sessions should pass ``credentials_dir``
        pointing inside it: outside the served root is not the same as out of
        the session's reach, and these are the keys to the session itself.
        """
        if self._cred_dir is None:
            if self._configured_cred_dir is not None:
                self._configured_cred_dir.mkdir(parents=True, exist_ok=True)
                self._configured_cred_dir.chmod(0o700)
                self._cred_dir = self._configured_cred_dir
            else:
                # No ``hud`` in the name: a session that can list the temp directory
                # should not learn what runs it.
                self._cred_dir = Path(tempfile.mkdtemp(prefix="ssh-"))
        return self._cred_dir

    def _write_hosts(self) -> Path:
        """The workspace's own ``/etc/hosts``: the host's, plus its peers.

        It is bound read-only over ``/etc/hosts`` inside the sandbox, where
        every session resolves names from it. Callers which protect credentials
        at a recognizable path can place this non-secret file separately so
        process arguments do not disclose that path.
        """
        hosts_file = Path("/etc/hosts")
        local_aliases = {*self.local_aliases, socket.gethostname()}
        peer_names = {peer.name for peer in self.peers}
        if collision := local_aliases & peer_names:
            raise ValueError(f"workspace local alias conflicts with peer {sorted(collision)[0]!r}")
        path = self._configured_hosts_path or self._credentials_dir() / "hosts"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            hosts_text(
                self.addresses,
                hosts_file.read_text() if hosts_file.is_file() else "",
                local_aliases=sorted(local_aliases),
            ),
            encoding="utf-8",
        )
        path.chmod(0o644)
        return path

    def _load_or_generate_host_key(self) -> tuple[asyncssh.SSHKey, str]:
        if self._ssh_host_key_path is not None:
            key = asyncssh.read_private_key(self._ssh_host_key_path)
        else:
            key_path = self._credentials_dir() / "host_ed25519"
            if key_path.exists():
                key = asyncssh.read_private_key(key_path)
            else:
                key = asyncssh.generate_private_key("ssh-ed25519")
                key.write_private_key(str(key_path))
                key.write_public_key(str(key_path.with_suffix(".pub")))
        return key, key.export_public_key().decode("ascii").strip()

    def _ensure_authorized_keys_file(self) -> Path:
        """Write the authorized_keys file asyncssh wants on disk."""
        creds = self._credentials_dir()
        auth_path = creds / "authorized_keys"
        pub_lines: list[str] = []

        if self._ssh_authorized_client_keys:
            pub_lines.extend(Path(p).read_text().strip() for p in self._ssh_authorized_client_keys)
        else:
            priv_path = creds / "client_ed25519"
            pub_path = priv_path.with_suffix(".pub")
            if not (priv_path.exists() and pub_path.exists()):
                client = asyncssh.generate_private_key("ssh-ed25519")
                client.write_private_key(str(priv_path))
                client.write_public_key(str(pub_path))
            pub_lines.append(pub_path.read_text().strip())
            self._client_key_path = priv_path

        auth_path.write_text("\n".join(pub_lines) + "\n", encoding="ascii")
        return auth_path

    def _requested_process_connections(
        self,
        process: asyncssh.SSHServerProcess[bytes],
    ) -> tuple[str, ...]:
        raw = getattr(process, "env", {}).get(PROCESS_CONNECTIONS_REQUEST)
        if raw is None:
            return ()
        try:
            requested = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid process connection request") from exc
        if not isinstance(requested, list) or not all(isinstance(name, str) for name in requested):
            raise ValueError("process connection request must be a list of names")
        names = tuple(dict.fromkeys(str(name) for name in requested))
        missing = [name for name in names if name not in self._process_connections]
        if missing:
            raise ValueError(f"process connection is not bound: {', '.join(missing)}")
        return names

    def _process_connection_targets(self, names: Sequence[str]) -> frozenset[tuple[str, int]]:
        addresses = self.addresses
        return frozenset(
            (addresses[peer.name], peer.port)
            for name in names
            for peer in (self._process_connections[name],)
        )

    async def _run_windows_session(
        self, process: asyncssh.SSHServerProcess[bytes], env: dict[str, str]
    ) -> None:
        """Run a session command on Windows in a worker thread, inside a job object."""
        # On Windows, asyncio.create_subprocess_exec uses the ProactorEventLoop's
        # IOCP machinery for process-exit notification.  When the IOCP event fires
        # after the subprocess coroutine has already returned (a race that can
        # happen even when communicate() calls wait() internally), it corrupts
        # asyncssh's IOCP state and permanently breaks the SSH session.
        # Running a blocking subprocess in a worker thread sidesteps IOCP
        # entirely: the blocking WaitForSingleObject in the worker thread drains
        # the process exit before the Future resolves, leaving no pending events.
        #
        # The command is split into an argv with shlex.split. cmd.exe launched
        # via CreateProcess does NOT search the CWD for batch files (only PATH),
        # so relative .bat paths are resolved to absolute below.
        if process.command:
            try:
                win_argv: list[str] = shlex.split(process.command, posix=False)
            except ValueError:
                win_argv = ["cmd.exe", "/c", process.command]
            if win_argv and win_argv[0].lower() in ("cmd", "cmd.exe"):
                win_argv = [
                    str(self.root / arg)
                    if (arg.lower().endswith(".bat") and not os.path.isabs(arg))
                    else arg
                    for arg in win_argv
                ]
        else:
            win_argv = ["cmd.exe"]

        def spawn() -> tuple[subprocess.Popen[bytes], _WindowsJob]:
            job = _WindowsJob()
            try:
                child = subprocess.Popen(
                    win_argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=str(self.root),
                    env=env,
                    creationflags=_CREATE_SUSPENDED,
                )
                try:
                    job.assign(child)
                    job.resume(child)
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
            except BaseException:
                job.close()
                raise
            return child, job

        try:
            loop = asyncio.get_running_loop()
            child, job = await loop.run_in_executor(None, spawn)
        except FileNotFoundError as exc:
            process.stderr.write(f"workspace: cannot spawn shell: {exc}\n".encode())
            process.exit(127)
            return
        except OSError as exc:
            process.stderr.write(f"workspace: cannot own shell process tree: {exc}\n".encode())
            process.exit(1)
            return

        communicate_task = asyncio.create_task(asyncio.to_thread(child.communicate))
        channel_closed_task = asyncio.create_task(process.channel.wait_closed())
        try:
            done, _ = await asyncio.wait(
                (communicate_task, channel_closed_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if channel_closed_task in done and not communicate_task.done():
                return
            stdout, stderr = await communicate_task
        finally:
            if not communicate_task.done():
                job.close()
                try:
                    async with asyncio.timeout(_PROCESS_CLOSE_TIMEOUT_S):
                        await asyncio.shield(communicate_task)
                except TimeoutError:
                    for pipe in (child.stdout, child.stderr):
                        if pipe is not None:
                            with contextlib.suppress(OSError):
                                pipe.close()
                    communicate_task.cancel()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            asyncio.gather(communicate_task, return_exceptions=True),
                            _PROCESS_CLOSE_TIMEOUT_S,
                        )
            else:
                job.close()
            channel_closed_task.cancel()
            await asyncio.gather(channel_closed_task, return_exceptions=True)

        if process.channel.is_closing():
            return
        if stdout:
            process.stdout.write(stdout)
        if stderr:
            process.stderr.write(stderr)
        assert child.returncode is not None
        process.exit(child.returncode)

    async def _handle_process(self, process: asyncssh.SSHServerProcess[bytes]) -> None:
        guard: ProcessConnectionGuard | None = None
        mount_view: Literal["workspace"] | list[str] = "workspace"
        privileges: Privileges | None = None
        try:
            pid = await self.sandbox_pid()
            # Sessions start from an exact environment, so a terminal's TERM has to
            # be put there deliberately: without it curses and tput have no
            # terminal description and fall back or fail outright.
            term_type = process.term_type
            wants_tty = bool(term_type)
            session_env = {"TERM": term_type} if term_type else None
            requested_connections = self._requested_process_connections(process)
            if self._process_connections:
                guard_interpreter = _process_guard_interpreter()
                if (
                    pid is None
                    or not self.supports_process_connections
                    or guard_interpreter is None
                ):
                    raise RuntimeError("process-bound connections require an isolated workspace")
                guard_directory = Path(
                    tempfile.mkdtemp(prefix="process-connection-", dir=self._credentials_dir())
                )
                guard = ProcessConnectionGuard(
                    guard_directory,
                    self._process_connection_targets(tuple(self._process_connections)),
                    self._process_connection_targets(requested_connections),
                )
                guard.start()
                sandbox_directory = str(Path(guard.sandbox_socket).parent)
                shell_command = (
                    ["bash", "-lc", process.command]
                    if process.command is not None
                    else ["bash", "-l"]
                )
                guarded_command = _guarded_process_argv(
                    guard_interpreter, guard, shell_command, identity=self._shell_identity()
                )
                argv = _payload_argv(guarded_command, self._full_env(session_env), ctty=wants_tty)
                privileges = Privileges()
                mount_view = self._view_argv(
                    network=True,
                    isolate_processes=False,
                    isolate_users=False,
                    bind_devices=True,
                    mounts=(
                        *self.mounts,
                        Mount("ro", src=str(guard.directory), dst=sandbox_directory),
                    ),
                    session=True,
                )
            else:
                # The session env reaches the shell only after any drop: an LD_PRELOAD
                # in it must never be in the environment of the root-run drop.
                argv = _payload_argv(process.command, self._full_env(session_env), ctty=wants_tty)
                if pid is not None:
                    privileges = self._privileges("workspace", no_new_privs=True)
                elif (identity := self._shell_identity()) is not None:
                    argv = entry_argv(argv, into=[], privileges=Privileges(identity=identity))
            if sys.platform != "win32":
                # Namespace/process wrappers must not receive caller-controlled
                # loader variables or server secrets. The inner payload injects
                # the session's actual environment after those wrappers.
                proc_env: dict[str, str] | None = {
                    "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                }
            else:
                proc_env = self._full_env(session_env)
        except Exception as exc:
            if guard is not None:
                guard.close()
            LOGGER.warning("workspace session setup failed: %s", exc)
            if not process.channel.is_closing():
                process.stderr.write(f"workspace: cannot prepare shell: {exc}\n".encode())
                process.exit(1)
            return

        if sys.platform == "win32":
            await self._run_windows_session(process, proc_env)
            return

        pty_pair = _open_pty(process) if wants_tty and pid is None else None
        local_outputs: list[ProcessOutput] = []
        sub: ProcessGroup | NamespaceProcess | None = None
        try:
            if pid is None:
                if pty_pair is None:
                    stdout_read, stdout_write = os.pipe()
                    stderr_read, stderr_write = os.pipe()
                    local_outputs = [
                        ProcessOutput(stdout_read),
                        ProcessOutput(stderr_read),
                    ]
                    try:
                        sub = await create_process_group_exec(
                            *argv,
                            stdin=asyncio.subprocess.PIPE,
                            stdout=stdout_write,
                            stderr=stderr_write,
                            cwd=str(self.root),
                            env=proc_env,
                        )
                        for output in local_outputs:
                            await output.start()
                    finally:
                        os.close(stdout_write)
                        os.close(stderr_write)
                else:
                    sub = await create_process_group_exec(
                        *argv,
                        stdin=pty_pair[1],
                        stdout=pty_pair[1],
                        stderr=pty_pair[1],
                        cwd=str(self.root),
                        env=proc_env,
                    )
            else:
                assert self._namespace is not None
                sub = await self._namespace.spawn(
                    argv,
                    cwd=self.root,
                    env=proc_env,
                    mount_view=mount_view,
                    tty=wants_tty,
                    terminal_size=process.get_terminal_size() if wants_tty else (80, 24, 0, 0),
                    persistent=guard is None,
                    session_owned=True,
                    privileges=privileges,
                )
                if guard is not None:
                    await guard.wait_ready()
        except BaseException as exc:
            for output in local_outputs:
                output.finish()
            if sub is not None:
                await sub.terminate()
            if guard is not None:
                guard.close()
            if pty_pair is not None:
                os.close(pty_pair[0])
                os.close(pty_pair[1])
            if isinstance(exc, FileNotFoundError):
                process.stderr.write(f"workspace: cannot spawn shell: {exc}\n".encode())
                process.exit(127)
                return
            if isinstance(exc, (OSError, RuntimeError)):
                process.stderr.write(f"workspace: cannot spawn shell: {exc}\n".encode())
                process.exit(1)
                return
            raise

        assert sub is not None
        if pty_pair is not None:
            # The child holds the terminal now; this side keeps only the master.
            os.close(pty_pair[1])
            stdin_writer, output = await _pty_streams(pty_pair[0])
            local_outputs.append(output)
            stdout_reader = output.reader
            stderr_reader = None
        elif isinstance(sub, NamespaceProcess):
            stdin_writer = sub.stdin
            stdout_reader = sub.stdout
            stderr_reader = sub.stderr
        else:
            stdin_writer = sub.process.stdin
            stdout_reader = local_outputs[0].reader
            stderr_reader = local_outputs[1].reader
        assert stdin_writer is not None
        assert stdout_reader is not None

        async def relay_stdin() -> None:
            try:
                while True:
                    try:
                        chunk = await process.stdin.read(65536)
                    except asyncssh.TerminalSizeChanged as resized:
                        # A resize arrives as an exception on the read rather
                        # than as data. It is not an asyncssh.Error, so left
                        # alone it would escape this coroutine and take the
                        # session's keyboard with it.
                        if pty_pair is not None:
                            _set_winsize(
                                pty_pair[0],
                                resized.width,
                                resized.height,
                                resized.pixwidth,
                                resized.pixheight,
                            )
                        elif isinstance(sub, NamespaceProcess):
                            await sub.resize(
                                resized.width,
                                resized.height,
                                resized.pixwidth,
                                resized.pixheight,
                            )
                        continue
                    if not chunk:
                        break
                    stdin_writer.write(chunk)
                    await stdin_writer.drain()
            except asyncssh.SignalReceived:
                await sub.terminate()
            except (asyncssh.Error, BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with contextlib.suppress(Exception):
                    if isinstance(sub, NamespaceProcess):
                        stdin_writer.write_eof()
                    else:
                        stdin_writer.close()

        stdin_task = asyncio.create_task(relay_stdin())
        # One stream on a terminal, where stderr shares the tty, two otherwise.
        output_tasks = [asyncio.create_task(forward_output(stdout_reader, process.stdout))]
        if stderr_reader is not None:
            output_tasks.append(asyncio.create_task(forward_output(stderr_reader, process.stderr)))
        wait_task = asyncio.create_task(
            sub.wait_status() if isinstance(sub, NamespaceProcess) else sub.wait()
        )
        channel_closed_task = asyncio.create_task(process.channel.wait_closed())
        returncode: int | None = None
        try:
            done, _ = await asyncio.wait(
                (wait_task, channel_closed_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if channel_closed_task in done and not wait_task.done():
                return
            returncode = await wait_task
        finally:
            # A command that ran to completion inside the sandbox keeps its
            # process group: `some-server &` is how an agent starts something
            # it means to use in the *next* command, and killing the group
            # here would take it down with the shell that launched it. The
            # sandbox is the lifetime boundary instead — discarding it at the
            # end of the rollout collapses the pid namespace and everything
            # left in it. An abandoned command or one running without a
            # sandbox is still torn down as a group.
            completed = wait_task.done() and not wait_task.cancelled()
            if pid is None or not completed:
                await sub.terminate()
            stdin_task.cancel()
            wait_task.cancel()
            channel_closed_task.cancel()
            await asyncio.gather(
                stdin_task,
                wait_task,
                channel_closed_task,
                return_exceptions=True,
            )
            if guard is not None:
                guard.close()
            for output in local_outputs:
                output.finish()
            if process.channel.is_closing():
                for task in output_tasks:
                    task.cancel()
                await asyncio.gather(*output_tasks, return_exceptions=True)
            else:
                await asyncio.gather(*output_tasks)

        if process.channel.is_closing():
            return
        assert returncode is not None
        process.exit(returncode)
