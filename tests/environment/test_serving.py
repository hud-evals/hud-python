from __future__ import annotations

import asyncio
import signal
import sys
from typing import TYPE_CHECKING

import pytest

from hud import Environment, HudTask
from hud.runtimes import LocalRuntime
from hud.types import Runtime
from hud.utils.process import inherit_environment
from tests.conftest import write_files
from tests.environment.conftest import wire
from tests.fixtures.environments import published_shell

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import HudEnv


def declare(name: str) -> str:
    return (
        "from pathlib import Path\n"
        "from hud import Environment\n"
        f"env = Environment({name!r})\n"
        "@env.shutdown\n"
        "async def _stopped():\n"
        f"    Path('stopped-{name}').write_text('stopped')\n"
    )


TREE = {
    "env.py": declare("from-env-py"),
    "stalls.py": declare("stalls")
    + "import asyncio\n"
    + '@env.template(id="stall")\nasync def stall():\n    yield "go"\n'
    + "    await asyncio.Event().wait()\n    yield 1.0\n",
    "shell.py": declare("shell")
    + 'env.workspace("box", track_files=False)\n'
    + '@env.template(id="idle")\nasync def idle():\n    yield "go"\n    yield 1.0\n',
}

SERVER = [sys.executable, "-m", "hud.environment"]
HUD_SERVE = [sys.executable, "-m", "hud.cli", "serve", "--port", "0"]


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    for name, content in TREE.items():
        (root / name).write_text(content)
    return root


def stopped(tree: Path) -> list[str]:
    return [entry.name for entry in tree.glob("stopped-*")]


async def announced_port(process: asyncio.subprocess.Process) -> int:
    assert process.stdout is not None
    async with asyncio.timeout(60):
        while line := await process.stdout.readline():
            text = line.decode().strip()
            if text.startswith("HUD_SERVE_PORT="):
                return int(text.removeprefix("HUD_SERVE_PORT="))
    assert process.stderr is not None
    raise AssertionError(f"exited without a port:\n{(await process.stderr.read()).decode()}")


@pytest.mark.parametrize(
    ("command", "served_name", "stop", "grading", "exit_code"),
    [
        pytest.param(
            [*HUD_SERVE, "env:env"], "from-env-py", signal.SIGINT, False, 0, id="hud-serve"
        ),
        pytest.param(
            [*SERVER, "stalls:env"], "stalls", signal.SIGTERM, True, 143, id="server-while-grading"
        ),
        pytest.param(
            [*HUD_SERVE, "stalls:env"],
            "stalls",
            signal.SIGTERM,
            True,
            143,
            id="hud-serve-while-grading",
        ),
    ],
)
async def test_a_serving_process_announces_its_port_and_runs_shutdown_hooks_on_a_signal(
    tree: Path,
    command: list[str],
    served_name: str,
    stop: signal.Signals,
    *,
    grading: bool,
    exit_code: int,
) -> None:
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=tree,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=inherit_environment({"NO_COLOR": "1"}),
    )
    try:
        port = await announced_port(process)
        async with wire(f"tcp://127.0.0.1:{port}") as control:
            hello = await control.call("hello", {"run_id": "run"})
            if grading:
                await control.call("tasks.setup", {"id": "stall", "args": {}})
                await control.send("tasks.grade", {"answer": "x"})
            process.send_signal(stop)
            code = await asyncio.wait_for(process.wait(), timeout=10)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()

    assert hello["result"] == {}
    assert code == exit_code
    assert stopped(tree) == [f"stopped-{served_name}"]


async def test_hud_serve_keeps_saved_keys_out_of_the_agents_shell(
    tree: Path, hud_env: HudEnv
) -> None:
    write_files(tree, {".env": "PROJECT_TOKEN=saved-in-the-project\n"})
    write_files(hud_env.home / ".hud", {".env": "USER_TOKEN=saved-by-hud-set\n"})
    process = await asyncio.create_subprocess_exec(
        *HUD_SERVE,
        "shell:env",
        cwd=tree,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=inherit_environment({"NO_COLOR": "1"}),
    )
    task = HudTask(env="shell", id="idle")
    try:
        runtime = Runtime(f"tcp://127.0.0.1:{await announced_port(process)}")
        async with (
            task.session(runtime, "run") as session,
            task.setup(session) as setup,
            published_shell(setup).open() as shell,
        ):
            seen = await shell.run("env")
    finally:
        if process.returncode is None:
            process.terminate()
            await process.wait()

    names = {line.partition("=")[0] for line in str(seen.stdout).splitlines()}
    assert "PATH" in names
    assert names.isdisjoint({"PROJECT_TOKEN", "USER_TOKEN"})


async def test_initialize_hooks_finish_before_hello_and_shutdown_hooks_run_in_reverse() -> None:
    env = Environment("ordered")
    log: list[str] = []

    @env.initialize
    async def first_up() -> None:
        await asyncio.sleep(0.1)
        log.append("first up")

    @env.initialize
    async def second_up() -> None:
        log.append("second up")

    @env.shutdown
    async def first_down() -> None:
        log.append("first down")

    @env.shutdown
    async def second_down() -> None:
        log.append("second down")

    task = HudTask(env=env.name, id="scenario")
    async with (
        LocalRuntime(env)(task) as runtime,
        task.session(runtime, "run"),
    ):
        seen_at_hello = list(log)

    assert seen_at_hello == ["first up", "second up"]
    assert log == ["first up", "second up", "second down", "first down"]
