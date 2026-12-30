from __future__ import annotations

import asyncio
import stat
import tempfile
from pathlib import Path

import asyncssh
import pytest

from hud import Environment
from hud.environment import Workspace
from hud.environment.client import connect
from hud.runtimes import LocalRuntime
from tests.fixtures.environments import published_shell, scenario

from .conftest import shell

TEMP = Path(tempfile.gettempdir()).resolve()


async def test_a_workspace_lives_exactly_while_its_environment_serves(tmp_path: Path) -> None:
    env = Environment("ws-env")
    env.workspace(tmp_path / "root")
    created_before_serving = (tmp_path / "root").exists()

    task = scenario(env)
    async with LocalRuntime(env)(env.name, None) as runtime:
        async with connect(runtime, "first") as client, client.setup(task.id, {}) as setup:
            first = published_shell(setup)
        async with connect(runtime, "again") as client, client.setup(task.id, {}) as setup:
            again = published_shell(setup)
        backing_port = env.capability("shell").url.port

    assert not created_before_serving
    assert (again.host_pubkey, again.client_key) == (first.host_pubkey, first.client_key)
    with pytest.raises(OSError):
        _, writer = await asyncio.open_connection("127.0.0.1", backing_port)
        writer.close()


async def test_session_credentials_live_privately_outside_the_served_root(tmp_path: Path) -> None:
    async with shell(tmp_path / "root") as (workspace, client):
        key_path = client.capability.client_key_path
        assert key_path is not None
        credentials = key_path.parent
        mode = stat.S_IMODE(credentials.stat().st_mode)
        listing = await client.run("ls -A", check=True)
        other = Workspace(tmp_path / "other")
        other_key_path = other.capability().client_key_path
        assert other_key_path is not None
        other_credentials = other_key_path.parent
        await other.stop()

    assert credentials.resolve().is_relative_to(TEMP)
    assert not credentials.is_relative_to(workspace.root)
    assert mode == 0o700
    assert other_credentials != credentials
    assert listing.stdout == ""
    assert not credentials.exists()


async def test_the_session_credentials_directory_does_not_name_hud(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "root")
    credentials = workspace.ssh_client_key_path.parent
    await workspace.stop()

    assert not credentials.name.lower().startswith("hud")


async def test_the_ssh_daemon_serves_no_sftp_subsystem(tmp_path: Path) -> None:
    async with shell(tmp_path / "root") as (_, client):
        with pytest.raises(asyncssh.ChannelOpenError):
            await client.conn.start_sftp_client()
