from __future__ import annotations

import asyncio
import os
import signal
import textwrap
from typing import TYPE_CHECKING

from hud import Environment, HudTask, Taskset
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtimes import LocalRuntime, SubprocessRuntime
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.runtimes.conftest import gone

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from hud import Run


def write(path: Path, source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))
    return path


LAB = """
from hud import Environment

env = Environment("lab")


@env.template()
async def solve():
    yield "go"
    yield 1.0
"""


async def test_a_package_entry_serves_the_env_its_relative_import_brings_in(
    tmp_path: Path,
) -> None:
    package = tmp_path / f"envs_{abs(hash(tmp_path)):x}"
    write(package / "__init__.py", "")
    write(package / "sums.py", LAB)
    entry = write(package / "env.py", "from .sums import env\n")

    trace = await rollout(
        HudTask(env="lab", id="solve"), ScriptedAgent("x"), runtime=SubprocessRuntime(entry)
    )

    assert (trace.reward, trace.grade.is_error) == (1.0, False)


WHERE = """
from pathlib import Path

from hud import Environment

env = Environment("{name}")


@env.template()
async def where():
    yield f"{name} serves from {{Path.cwd()}}"
    yield 1.0
"""


async def test_a_source_with_several_envs_serves_the_one_the_runtime_names(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    write(root / "alpha.py", WHERE.format(name="alpha"))
    write(root / "beta.py", WHERE.format(name="beta"))
    source = write(
        root / "env.py", "from alpha import env as alpha\nfrom beta import env as beta\n"
    )
    rows = [HudTask(env=name, id="where", slug=name) for name in ("alpha", "beta")]
    prompts = []

    class Reader(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            prompts.append(prompt.split(" serves", maxsplit=1)[0])

    await Taskset("mixed", rows).run(Reader(), runtime=SubprocessRuntime(source, "beta"))
    unnamed = await Taskset("mixed", rows[:1]).run(Reader(), runtime=SubprocessRuntime(source))

    assert prompts == ["beta", "beta"]
    assert "select one by name" in (unnamed.traces[0].error or "")


async def test_a_child_process_serves_from_its_sources_directory(tmp_path: Path) -> None:
    source = write(tmp_path / "project" / "env.py", WHERE.format(name="lab"))
    prompts = []

    class Reader(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            prompts.append(prompt)

    await rollout(HudTask(env="lab", id="where"), Reader(), runtime=SubprocessRuntime(source))

    assert prompts == [f"lab serves from {tmp_path / 'project'}"]


async def test_a_template_can_import_a_sibling_module_while_it_runs(tmp_path: Path) -> None:
    write(tmp_path / "lazy_helper.py", "ANSWER = 'from the sibling'\n")
    source = write(
        tmp_path / "env.py",
        """
        from hud import Environment

        env = Environment("lab")


        @env.template()
        async def solve():
            import lazy_helper

            answer = yield "go"
            yield 1.0 if answer == lazy_helper.ANSWER else 0.0
        """,
    )

    trace = await rollout(
        HudTask(env="lab", id="solve"),
        ScriptedAgent("from the sibling"),
        runtime=SubprocessRuntime(source),
    )

    assert (trace.reward, trace.grade.is_error) == (1.0, False)


def test_a_live_environment_serves_rollouts_from_one_event_loop_after_another() -> None:
    env = Environment("lab")

    @env.template()
    async def solve():
        yield "go"
        yield 1.0

    row = solve()
    rewards = [
        asyncio.run(
            Taskset(row.slug, [row]).run(ScriptedAgent("x"), runtime=LocalRuntime(env), group=2)
        ).reward
        for _ in range(2)
    ]

    assert rewards == [1.0, 1.0]


async def test_an_env_whose_initialize_raises_is_still_shut_down() -> None:
    events = []
    env = Environment("lab")

    @env.initialize
    async def explode() -> None:
        raise RuntimeError("daemon failed to start")

    @env.shutdown
    async def down() -> None:
        events.append("shut down")

    @env.template()
    async def solve():
        yield "go"
        yield 1.0

    trace = await rollout(solve(), ScriptedAgent("x"), runtime=LocalRuntime(env))

    assert trace.error is not None
    assert "daemon failed to start" in trace.error
    assert events == ["shut down"]


async def test_a_child_that_exits_before_serving_reports_its_output_and_takes_its_children(
    tmp_path: Path,
) -> None:
    source = write(
        tmp_path / "env.py",
        """
        import asyncio
        import sys
        from pathlib import Path

        from hud import Environment

        env = Environment("leaky")


        @env.initialize
        async def start():
            child = await asyncio.create_subprocess_exec("sleep", "120")
            Path("child.pid").write_text(str(child.pid))
            print("daemon starting", file=sys.stderr, flush=True)
            raise SystemExit(3)
        """,
    )

    trace = await rollout(
        HudTask(env="leaky", id="solve"), ScriptedAgent("x"), runtime=SubprocessRuntime(source)
    )

    assert trace.error is not None
    assert trace.error.startswith("[provisioning] ")
    assert "exited with code 3" in trace.error
    assert "daemon starting" in trace.error
    pid = int((tmp_path / "child.pid").read_text())
    try:
        await eventually(lambda: gone(pid), within=5)
    finally:
        if not gone(pid):
            os.kill(pid, signal.SIGKILL)


async def test_a_child_streams_its_output_to_the_terminal(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = write(
        tmp_path / "env.py",
        """
        import sys

        from hud import Environment

        env = Environment("lab")


        @env.initialize
        async def start():
            print("x" * 100_000, flush=True)
            print("environment booted", flush=True)
            print("y" * 100_000, file=sys.stderr, flush=True)
            print("environment warning", file=sys.stderr, flush=True)


        @env.template()
        async def solve():
            print("solving", flush=True)
            yield "go"
            yield 1.0
        """,
    )

    trace = await rollout(
        HudTask(env="lab", id="solve"), ScriptedAgent("x"), runtime=SubprocessRuntime(source)
    )

    out, err = capfd.readouterr()
    assert (trace.reward, trace.grade.is_error) == (1.0, False)
    assert "x" * 100_000 + "\nenvironment booted\n" in out
    assert "solving\n" in out
    assert "y" * 100_000 + "\nenvironment warning\n" in err
