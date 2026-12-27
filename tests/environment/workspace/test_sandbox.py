from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from hud import Environment
from hud.environment import Mount, Workspace
from hud.environment.egress import Peer
from hud.environment.workspace import MountKind, usable_bwrap
from hud.runtimes import LocalRuntime
from hud.utils.process import inherit_environment
from tests.conftest import SANDBOX, eventually

from .conftest import shell

IDENTITY = "echo $(id -u) $(id -g) $(id -G)"
CAP_NET_ADMIN, CAP_NET_RAW, CAP_SYS_ADMIN = 12, 13, 21


def traversable_tempdir() -> Path:
    parent = Path(tempfile.mkdtemp(dir="/tmp"))
    parent.chmod(0o755)
    return parent


@pytest.mark.parametrize(
    ("kind", "option"),
    [("tmpfs", {"optional": True}), ("symlink", {"optional": True}), ("ro", {"mode": 0o755})],
    ids=["optional-tmpfs", "optional-symlink", "mode-on-a-bind"],
)
def test_a_mount_refuses_an_option_its_kind_ignores(
    kind: MountKind, option: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match=f"not {kind!r}"):
        Mount(kind, src="/src", dst="/dst", **option)


def namespace(kind: str) -> str:
    return str(Path(f"/proc/self/ns/{kind}").readlink())


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param(
            {"shell_uid": 1000},
            None,
            id="shell-uid-is-a-no-op-off-root",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="needs a non-root server"),
        ),
        pytest.param(
            {"require_isolation": True, "shell_uid": 1000},
            "1000 1000 1000",
            id="dropped-to-shell-uid",
            marks=SANDBOX,
        ),
        pytest.param(
            {"require_isolation": True, "shell_uid": 1000, "shell_gid": 2000},
            "1000 2000 2000",
            id="dropped-keeps-the-declared-group",
            marks=SANDBOX,
        ),
    ],
)
async def test_a_session_runs_as_the_identity_the_workspace_was_given(
    tmp_path: Path, options: dict[str, Any], expected: str | None
) -> None:
    async with shell(tmp_path / "root", **options) as (_, client):
        identity = (await client.run(IDENTITY, check=True)).stdout
        no_new_privs = (await client.run("grep NoNewPrivs /proc/self/status", check=False)).stdout

    if expected is None:
        sandboxed = usable_bwrap() is not None
        assert str(identity).split()[0] == str(0 if sandboxed else os.getuid())
    else:
        assert str(identity).strip() == expected
        assert str(no_new_privs).split() == ["NoNewPrivs:", "1"]


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_dropped_session_has_a_world_writable_tmp(tmp_path: Path) -> None:
    async with shell(tmp_path / "root", require_isolation=True, shell_uid=1000) as (_, client):
        result = await client.run("stat -c %a /tmp && touch /tmp/scratch", check=False)

    assert (result.exit_status, str(result.stdout).strip()) == (0, "1777")


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_only_the_workspace_directory_is_handed_to_the_shell_uid(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("x = 1\n")

    async with shell(root, shell_uid=1000):
        owners = {
            path.name: path.stat().st_uid for path in (root, root / "pkg", root / "pkg" / "mod.py")
        }

    assert owners == {"root": 1000, "pkg": 0, "mod.py": 0}


def isolation_unavailable(_: pytest.MonkeyPatch) -> dict[str, Any]:
    if usable_bwrap() is not None:
        pytest.skip("this host can sandbox")
    return {"require_isolation": True}


def chown_denied(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    def deny(*_: object) -> None:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(os, "lchown", deny)
    return {"shell_uid": 1000}


@pytest.mark.parametrize(
    ("cause", "error", "message"),
    [
        pytest.param(
            isolation_unavailable,
            RuntimeError,
            "isolation was required",
            id="isolation-required-without-bwrap",
        ),
        pytest.param(
            chown_denied, PermissionError, "not permitted", id="handoff-chown-denied", marks=SANDBOX
        ),
    ],
)
async def test_a_workspace_that_cannot_wall_its_sessions_refuses_to_serve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cause: Any,
    error: type[Exception],
    message: str,
) -> None:
    workspace = Workspace(tmp_path / "root", **cause(monkeypatch))

    with pytest.raises(error, match=message):
        await workspace.start()


@pytest.mark.e2e
@pytest.mark.sandbox
@pytest.mark.parametrize("guest_path", ["/workspace", "/tmp/hud-coding/123/workspace"])
async def test_the_shell_user_reads_and_writes_the_guest_workspace(
    tmp_path: Path, guest_path: str
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "input.txt").write_text("hello\n")
    command = f"id -u; cat {guest_path}/input.txt; echo written > {guest_path}/output.txt"
    async with shell(
        root, guest_path=guest_path, network=False, shell_uid=1000, require_isolation=True
    ) as (workspace, client):
        session = await client.run(command, check=False)
        await workspace.terminate_sessions()
        captured = await workspace.run(["sh", "-c", command], scope="environment")

    assert (session.exit_status, session.stdout) == (0, "1000\nhello\n")
    assert (captured.returncode, captured.stdout) == (0, b"1000\nhello\n")
    assert (root / "output.txt").read_text() == "written\n"


def sandboxes_over(root: Path) -> list[int]:
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and Path(argv[0].decode()).name == "bwrap" and str(root).encode() in argv:
            pids.append(int(proc.name))
    return pids


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_setup_starts_the_sandbox_before_the_templates_own_code(tmp_path: Path) -> None:
    env = Environment("warm")
    env.workspace(tmp_path, track_files=False, require_isolation=True)
    started: list[int] = []

    @env.template()
    async def scenario():
        started.extend(sandboxes_over(tmp_path))
        yield "go"
        yield 1.0

    task = scenario()
    async with LocalRuntime(env)(task) as runtime:
        assert sandboxes_over(tmp_path) == []
        async with task.session(runtime, "run") as session, task.setup(session):
            assert started != []


HELD_SANDBOX = """
import asyncio, sys
from hud.environment import Workspace

async def main():
    workspace = Workspace(sys.argv[1], require_isolation=True, credentials_dir=sys.argv[2])
    await workspace.start()
    await workspace.sandbox_pid()
    print("ready", flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
"""


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_sandbox_ends_when_the_process_serving_it_is_killed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    server = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        HELD_SANDBOX,
        str(root),
        str(tmp_path / "credentials"),
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert server.stdout is not None
        ready = await asyncio.wait_for(server.stdout.readline(), 60)
        held = sandboxes_over(root)
    finally:
        server.kill()
        await server.wait()
    await eventually(lambda: sandboxes_over(root) == [])

    assert ready == b"ready\n"
    assert held != []


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_concurrent_sessions_share_one_sandbox(tmp_path: Path) -> None:
    async with shell(
        tmp_path / "root", guest_path="/app", network=True, require_isolation=True
    ) as (_, client):
        seen = await asyncio.gather(
            *(client.run("readlink /proc/self/ns/pid; pwd", check=True) for _ in range(4))
        )
        started = await client.run("sleep 300 >/dev/null 2>&1 & echo $!", check=True)
        visible = await client.run(f"kill -0 {str(started.stdout).strip()}", check=False)

    assert len({result.stdout for result in seen}) == 1
    assert str(seen[0].stdout).splitlines()[1] == "/app"
    assert visible.exit_status == 0


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_commands_arriving_while_the_sandbox_starts_wait_for_it(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "root", require_isolation=True)

    async def arrive(delay: float) -> int | None:
        await asyncio.sleep(delay)
        return (await workspace.run(["true"])).returncode

    await workspace.start()
    try:
        returncodes = await asyncio.gather(*(arrive(index * 0.02) for index in range(8)))
    finally:
        await workspace.stop()

    assert returncodes == [0] * 8


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_discarding_the_sandbox_ends_its_detached_processes(tmp_path: Path) -> None:
    marker = str(tmp_path / "detached")

    def detached_running() -> bool:
        for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                if marker.encode() in cmdline.read_bytes().split(b"\0"):
                    return True
            except OSError:
                continue
        return False

    async with shell(tmp_path / "root", require_isolation=True) as (workspace, client):
        await client.run(
            f"setsid sh -c 'sleep 600; :' {shlex.quote(marker)} >/dev/null 2>&1 &", check=True
        )
        await eventually(detached_running)
        await workspace.discard_sandbox()
        await eventually(lambda: not detached_running())
        fresh = await client.run("printf fresh", check=True)

    assert fresh.stdout == "fresh"


@pytest.mark.e2e
@pytest.mark.sandbox
@pytest.mark.parametrize(
    ("allowed_hosts", "network", "own_network"),
    [
        pytest.param({"example.com"}, True, True, id="a-policy-needs-a-network-to-apply-to"),
        pytest.param(set(), True, True, id="declared-unreachable"),
        pytest.param(None, False, True, id="no-network"),
        pytest.param(None, True, False, id="the-hosts-network"),
    ],
)
async def test_sessions_get_a_network_of_their_own_exactly_when_the_task_bounds_it(
    tmp_path: Path, allowed_hosts: set[str] | None, *, network: bool, own_network: bool
) -> None:
    async with shell(
        tmp_path / "root", allowed_hosts=allowed_hosts, network=network, require_isolation=True
    ) as (_, client):
        session = str((await client.run("readlink /proc/self/ns/net", check=True)).stdout).strip()

    assert (session != namespace("net")) is own_network


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_verifier_run_joins_the_sandbox_and_an_isolated_one_gets_its_own_network(
    tmp_path: Path,
) -> None:
    namespaces = "readlink /proc/self/ns/pid; readlink /proc/self/ns/net"
    probe = ["sh", "-c", namespaces]
    async with shell(tmp_path / "root", require_isolation=True) as (workspace, client):
        session = str((await client.run(namespaces, check=True)).stdout)
        joined = await workspace.run(probe, identity=None, max_wait=10)
        isolated = await workspace.run(probe, isolated=True, identity=None, max_wait=10)

    session_pid, session_net = session.split()
    assert joined.stdout.decode().split() == [session_pid, session_net]
    assert isolated.returncode == 0
    assert isolated.stdout.decode().split()[1] not in {session_net, namespace("net")}


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_verifier_gets_a_disposable_writable_hosts_file(tmp_path: Path) -> None:
    async with shell(tmp_path / "root", require_isolation=True) as (workspace, client):
        before = (await client.run("cat /etc/hosts", check=True)).stdout
        written = await workspace.run(
            ["sh", "-c", "echo '127.0.0.1 verifier-added' >> /etc/hosts && cat /etc/hosts"],
            identity=None,
            writable_hosts=True,
        )
        after = (await client.run("cat /etc/hosts", check=True)).stdout

    assert written.returncode == 0
    assert written.stdout.decode() == f"{before}127.0.0.1 verifier-added\n"
    assert after == before


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_sessions_share_a_tmp_that_commands_the_environment_runs_do_not_see(
    tmp_path: Path,
) -> None:
    probe = "test -e /tmp/left-by-a-session; echo $?"
    async with shell(tmp_path / "root", require_isolation=True) as (workspace, client):
        await client.run("touch /tmp/left-by-a-session", check=True)
        session = await client.run(probe, check=True)
        joined = await workspace.run(["sh", "-c", probe])
        isolated = await workspace.run(["sh", "-c", probe], isolated=True)

    assert session.stdout == "0\n"
    assert (joined.returncode, joined.stdout) == (0, b"1\n")
    assert (isolated.returncode, isolated.stdout) == (0, b"1\n")


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_ending_the_sessions_keeps_environment_processes_and_the_sandbox() -> None:
    parent = traversable_tempdir()
    try:
        async with shell(parent / "root", network=True, require_isolation=True) as (
            workspace,
            client,
        ):
            infrastructure = await workspace.launch(
                ["sh", "-c", "id -u; id -g; exec sleep 300"],
                identity=(1000, 2000),
                no_new_privs=False,
                persistent=True,
                scope="environment",
            )
            ids = [await infrastructure.stdout.readline() for _ in range(2)]
            session = await client.conn.create_process("sleep 300")
            sandbox = (await client.run("readlink /proc/self/ns/pid", check=True)).stdout

            await workspace.terminate_sessions()

            await asyncio.wait_for(session.wait_closed(), 5)
            after = (await client.run("readlink /proc/self/ns/pid", check=True)).stdout
            still_running = infrastructure.returncode is None
            await infrastructure.terminate()
    finally:
        shutil.rmtree(parent, ignore_errors=True)

    assert ids == [b"1000\n", b"2000\n"]
    assert still_running
    assert after == sandbox


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_the_sandbox_keeps_every_id_the_container_has(tmp_path: Path) -> None:
    uid_map = await asyncio.to_thread(Path("/proc/self/uid_map").read_text)
    ranges = [line.split() for line in uid_map.splitlines()]
    async with shell(tmp_path / "root", require_isolation=True) as (_, client):
        mapped = str((await client.run("cat /proc/self/uid_map", check=True)).stdout)

    assert [line.split() for line in mapped.splitlines()] == [
        [inside, inside, count] for inside, _, count in ranges
    ]


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_task_image_without_util_linux_runs_its_processes_dropped() -> None:
    busybox = shutil.which("busybox")
    assert busybox is not None, "the sandbox lane installs busybox-static"
    parent = traversable_tempdir()
    image = parent / "image"
    (image / "usr" / "bin").mkdir(parents=True)
    shutil.copy(busybox, image / "usr" / "bin" / "busybox")
    for applet in ("sh", "sleep", "env", "id", "grep"):
        (image / "usr" / "bin" / applet).symlink_to("busybox")
    report = ["sh", "-c", "id -u; id -g; grep CapBnd /proc/self/status"]
    try:
        async with shell(
            parent / "root",
            require_isolation=True,
            system_mounts=[
                Mount("ro", src=str(image / "usr"), dst="/usr"),
                Mount("symlink", src="usr/bin", dst="/bin"),
                Mount("proc", dst="/proc"),
                Mount("dev", dst="/dev"),
                Mount("tmpfs", dst="/tmp", mode=0o1777),
            ],
        ) as (workspace, _):
            launched = await (await workspace.launch(report, identity=(1000, 2000))).complete()
            isolated = await workspace.run(report, isolated=True, identity=(1000, 2000))
    finally:
        shutil.rmtree(parent, ignore_errors=True)

    dropped = (1 << CAP_SYS_ADMIN) | (1 << CAP_NET_ADMIN) | (1 << CAP_NET_RAW)
    for result in (launched, isolated):
        assert (result.returncode, result.stderr) == (0, b"")
        uid, gid, bounding = result.stdout.decode().splitlines()
        assert (uid, gid) == ("1000", "2000")
        assert int(bounding.split()[1], 16) & dropped == 0


@pytest.mark.e2e
@pytest.mark.sandbox
@pytest.mark.parametrize(
    ("options", "present", "absent"),
    [
        pytest.param(
            {
                "peers": [Peer("db", 5432)],
                "local_aliases": ["main"],
                "ports": [5432],
                "allowed_hosts": {"pypi.org"},
                "shell_uid": 1000,
            },
            {"main": "127.0.0.1", "db": "127.0.0.2", socket.gethostname(): "127.0.0.1"},
            [],
            id="peers-and-aliases-resolve-for-any-identity",
        ),
        pytest.param(
            {"peers": [Peer("db", 5432)], "mounts": [Mount("ro", src="/etc", dst="/etc")]},
            {"db": "127.0.0.1"},
            [],
            id="peers-resolve-under-an-etc-the-task-mounts",
        ),
        pytest.param(
            {"allowed_hosts": set()}, {"localhost": "127.0.0.1"}, [], id="localhost-without-peers"
        ),
        pytest.param(
            {"peers": [Peer("db", 5432)], "network": True},
            {},
            ["db"],
            id="the-host-etc-hosts-where-the-network-is-shared",
        ),
    ],
)
async def test_a_declared_peer_is_a_name_sessions_resolve(
    tmp_path: Path,
    options: dict[str, Any],
    present: dict[str, str],
    absent: list[str],
) -> None:
    async with shell(tmp_path / "root", require_isolation=True, **options) as (_, client):
        hosts = str((await client.run("cat /etc/hosts", check=True)).stdout)

    resolves: dict[str, set[str]] = {}
    for line in hosts.splitlines():
        fields = line.split("#", 1)[0].split()
        for name in fields[1:]:
            resolves.setdefault(name, set()).add(fields[0])
    missing = {
        name: address
        for name, address in present.items()
        if address not in resolves.get(name, set())
    }
    assert missing == {}
    assert [name for name in absent if name in resolves] == []


FAKE_BWRAP = """#!/bin/sh
for arg in "$@"; do
  case "$arg" in {refused}) echo "direct kernel failure" >&2; exit 1 ;; esac
done
{succeed}
"""


PUBLISHED_ISOLATION = """
import asyncio, sys
from hud.environment import Workspace

async def main():
    for attempt in range(2):
        workspace = Workspace(sys.argv[1], require_isolation=True)
        if attempt == 0:
            print(workspace.capability().isolation)
        try:
            if not workspace.bwrap_available:
                await workspace.start()
        except RuntimeError as exc:
            print(exc)
        finally:
            await workspace.stop()

asyncio.run(main())
"""


@pytest.mark.parametrize(
    ("refused", "isolation", "staged"),
    [
        pytest.param("*", "none", False, id="unusable-install"),
        pytest.param("--never", "bwrap", False, id="usable-install"),
        pytest.param("*", "bwrap", True, id="usable-fallback"),
    ],
)
def test_a_workspace_publishes_bwrap_isolation_only_when_bubblewrap_works(
    tmp_path: Path, refused: str, isolation: str, *, staged: bool
) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, script in {
        "bwrap": FAKE_BWRAP.format(refused=refused, succeed="exit 0"),
        "true": "#!/bin/sh\nexit 0\n",
        "setpriv": '#!/bin/sh\nshift 2\nexec "$@"\n',
        "unshare": (
            "#!/bin/sh\nexit 0\n"
            if staged
            else "#!/bin/sh\necho 'staged namespace failure' >&2\nexit 1\n"
        ),
    }.items():
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)

    probe = subprocess.run(
        [sys.executable, "-c", PUBLISHED_ISOLATION, str(tmp_path / "root")],
        env=inherit_environment({"PATH": str(tools)}),
        capture_output=True,
        text=True,
        check=True,
    )

    published, *errors = probe.stdout.splitlines()
    assert published == isolation
    if isolation == "none":
        assert len(errors) == 2
        for cause in ("direct kernel failure", "staged namespace failure"):
            assert cause in probe.stderr
            assert all(cause in error for error in errors)
    else:
        assert errors == []
