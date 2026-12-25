"""What hud v0.7.0 removes warns once in the user's process, and hud's own use stays silent."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.conftest import write_files

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import HudEnv

ENV_PY = """
from hud import Environment

env = Environment("demo")


@env.template()
async def solve(n: int = 0):
    yield "go"
    yield 1.0
"""
PROJECT = {
    "tasks.py": "from env import solve\n\nfirst = solve(n=1)\ntasks = [first, solve(n=2)]\n",
    "suite.py": "from env import solve\n\nSUITE = [solve(n=3)]\n",
    "frozen.py": "from env import solve\n\ntasks = (solve(n=4),)\n",
}
SIGNED_IN_ENV_PY = ENV_PY.replace(
    "import Environment", "import Environment\nfrom hud.utils.platform import PlatformClient"
).replace('    yield "go"', '    PlatformClient.from_settings()\n    yield "go"')
SCRIPT = """
import asyncio

from env import solve
from hud import Taskset
from hud.agents.base import Agent
from hud.runtime import LocalRuntime, SubprocessRuntime


class Answers(Agent):
    async def __call__(self, run):
        run.trace.content = "done"


async def main():
    agent = Answers()
    taskset = Taskset.from_file("tasks.py")
    for _ in range(2):
        {body}


if __name__ == "__main__":
    asyncio.run(main())
"""
KEPT = """job = await taskset.run(agent, runtime=SubprocessRuntime("env.py"), group=2)
        assert job.reward == 1.0"""


def warned(cwd: Path, body: str, env_py: str = ENV_PY) -> list[str]:
    """The deprecations a script running ``body`` twice prints."""
    write_files(cwd, {**PROJECT, "env.py": env_py, "script.py": SCRIPT.replace("{body}", body)})
    result = subprocess.run(
        [sys.executable, "script.py"],
        cwd=cwd,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return re.findall(r"HudDeprecationWarning: (.*)", result.stderr)


@pytest.mark.parametrize(
    ("body", "subject", "instead"),
    [
        ("await solve().run(agent)", "`Task.run`", "`Taskset(name, [task]).run(agent)`"),
        (
            'await taskset.run(agent, runtime=LocalRuntime("env.py"), group=2)',
            "`LocalRuntime` with a source path ('env.py')",
            "`SubprocessRuntime`",
        ),
        (
            'Taskset.from_file("suite.py")',
            "Reading tasks from outside the list `tasks`",
            "the list `tasks`",
        ),
        (
            'Taskset.from_file("frozen.py")',
            "Reading tasks from outside the list `tasks`",
            "the list `tasks`",
        ),
    ],
)
def test_a_form_hud_v0_7_removes_warns_once_with_its_replacement(
    body: str, subject: str, instead: str, tmp_path: Path, hud_env: HudEnv
) -> None:
    (message,) = warned(tmp_path, body)

    assert message.startswith(subject)
    assert "is deprecated and will be removed in hud v0.7.0" in message
    assert instead in message


@pytest.mark.parametrize("dotfile", [".env", "home"])
def test_a_script_is_warned_once_that_its_settings_come_from_a_dotfile(
    dotfile: str, tmp_path: Path, hud_env: HudEnv
) -> None:
    path = tmp_path / ".env" if dotfile == ".env" else hud_env.home / ".hud" / ".env"
    write_files(path.parent, {".env": "HUD_TRACE_DIR=traces\nHUD_API_KEY=k\nUNRELATED=1\n"})

    (message,) = warned(tmp_path, KEPT, SIGNED_IN_ENV_PY)

    assert message.startswith("Reading `HUD_API_KEY`, `HUD_TRACE_DIR` from `.env` or ")
    assert "uv run --env-file .env" in message


def test_the_kept_forms_with_exported_settings_print_no_deprecation(
    tmp_path: Path, hud_env: HudEnv
) -> None:
    write_files(tmp_path, {".env": "HUD_TRACE_DIR=traces\n"})
    hud_env.set(HUD_TRACE_DIR="exported")

    assert warned(tmp_path, KEPT) == []
