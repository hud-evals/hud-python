from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from hud import Agent, Environment, HudTask, Task, Taskset
from hud.capabilities import Command, File, MCPCall
from hud.runtimes import LocalRuntime
from hud.types import ComposeProject, RuntimeConfig, Solution, Volume
from tests.conftest import eventually

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_a_taskset_written_to_a_data_file_reads_back_row_for_row(
    suffix: str, tmp_path: Path
) -> None:
    project = tmp_path / "repo" / "project"
    project.mkdir(parents=True)
    (project / "compose.yaml").write_text("services:\n  main:\n    image: lab\n")
    rows = [
        HudTask(env="lab", id="add", args={"a": 2, "b": 3}),
        HudTask.model_validate(
            {
                "env": "lab",
                "id": "add",
                "args": {"a": 1, "b": 1},
                "slug": "one-plus-one",
                "solution": {"actions": [], "answer": "2"},
                "timeout": 30.0,
                "metadata": {"difficulty": "easy"},
                "runtime_config": {
                    "image": "registry.test/trainer:1",
                    "resources": {
                        "cpu": 8,
                        "gpu": {"type": ["H100", "A100"], "count": 2},
                        "tpu": {"type": "v5e", "topology": "2x4"},
                    },
                    "limits": {"startup_timeout_s": 600},
                    "volumes": None,
                },
                "verifier": {
                    "env": "judge",
                    "id": "verify",
                    "args": {"expected": "2"},
                    "runtime_config": {"image": "judge:1"},
                },
            }
        ),
        HudTask(
            env="compose",
            id="solve",
            runtime_config=RuntimeConfig(
                compose=ComposeProject(document=project / "compose.yaml", service_access=True)
            ),
        ),
    ]

    written = Taskset("demo", rows).to_file(tmp_path / "repo" / "out" / f"tasks{suffix}")
    loaded = Taskset.from_file(written)
    (tmp_path / "repo").rename(tmp_path / "moved")
    *_, moved = Taskset.from_file(tmp_path / "moved" / "out" / f"tasks{suffix}")

    assert loaded.name == "tasks"
    assert [row.model_dump() for row in loaded] == [row.model_dump() for row in rows]
    provided = RuntimeConfig(volumes=[Volume(name="data", path="/data")])
    assert provided.with_overrides(loaded["one-plus-one"].runtime_config).volumes is None
    assert moved.runtime_config is not None
    assert moved.runtime_config.compose is not None
    assert moved.runtime_config.compose.document == tmp_path / "moved" / "project" / "compose.yaml"


SOURCE = """
from hud import Environment, Taskset

env = Environment("lab")


@env.template()
async def solve(n: int):
    yield "go"
    yield 1.0


unlisted = solve(n=1)
tasks = [solve(n=2), solve(n=3)]
"""


def test_a_bad_row_is_reported_with_its_file_and_position(tmp_path: Path) -> None:
    source = tmp_path / "tasks.jsonl"
    source.write_text('{"env": "sums", "id": "add"}\n{"env": "sums"}\n')

    with pytest.raises(ValueError, match=r"tasks\.jsonl: task 2: 'id': Field required"):
        Taskset.from_file(source)


def test_a_python_source_holds_what_its_tasks_variable_lists(tmp_path: Path) -> None:
    (tmp_path / "tasks.py").write_text(SOURCE)

    loaded = Taskset.from_file(tmp_path / "tasks.py")

    assert loaded.name == "tasks"
    assert sorted(row.args["n"] for row in loaded if isinstance(row, HudTask)) == [2, 3]


@pytest.mark.parametrize(
    "listed", ["rows = [solve(n=1)]", "tasks = solve(n=1)", "tasks = ['solve']"]
)
def test_a_python_source_whose_tasks_cannot_be_read_does_not_load(
    tmp_path: Path, listed: str
) -> None:
    (tmp_path / "tasks.py").write_text(SOURCE.partition("unlisted")[0] + listed)

    with pytest.raises(ValueError, match=r"tasks\.py"):
        Taskset.from_file(tmp_path / "tasks.py")


def test_a_python_source_that_lists_a_taskset_keeps_its_name_and_id(tmp_path: Path) -> None:
    (tmp_path / "tasks.py").write_text(
        f'{SOURCE}tasks = Taskset("sums", [solve(n=4)], taskset_id="sums-id")\n'
    )

    loaded = Taskset.from_file(tmp_path / "tasks.py")

    assert (loaded.name, loaded.taskset_id, len(loaded)) == ("sums", "sums-id", 1)


def test_a_directory_holds_the_tasks_of_every_source_in_it(tmp_path: Path) -> None:
    root = tmp_path / "suite"
    root.mkdir()
    (root / "first.py").write_text(SOURCE)
    (root / "second.py").write_text(f'{SOURCE}tasks = Taskset("inner", [solve(n=4)])\n')
    (root / "conftest.py").write_text("raise RuntimeError('not a task source')\n")

    loaded = Taskset.from_file(root)

    assert loaded.name == "suite"
    assert sorted(row.args["n"] for row in loaded if isinstance(row, HudTask)) == [2, 3, 4]


def test_a_solution_stored_by_an_earlier_release_loads(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    taskset_id = "eeeeeeee-0000-4000-8000-000000000001"
    solve = {"path": "solve.sh", "content": "echo hi", "encoding": "utf-8", "executable": True}
    stored = {
        "kind": "solution",
        "steps": [
            {"kind": "ssh", "files": [solve], "command": "/solution/solve.sh", "env": {}},
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 2}},
        ],
        "answer": None,
        "setup_args": {"stage_solution": True},
    }
    row = {"name": "a", "env": "lab", "scenario": "solve", "args": {}, "validation": [stored]}
    services.route(
        "api",
        "GET",
        f"/v2/tasksets/{taskset_id}/export",
        json={"name": "harbor", "tasks": [row]},
    )

    loaded = Taskset.from_api(taskset_id)

    assert loaded["a"].solution == Solution(
        actions=[
            Command(
                files=[File(path="/solution/solve.sh", content=b"echo hi", executable=True)],
                command="/solution/solve.sh",
            ),
            MCPCall(name="add", arguments={"amount": 2}),
        ],
    )


@pytest.mark.parametrize("reference", ["SheetBench-50", "eeeeeeee-0000-4000-8000-000000000001"])
def test_a_platform_taskset_loads_by_name_or_id(
    reference: str, services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    taskset_id = "eeeeeeee-0000-4000-8000-000000000001"
    services.route(
        "api",
        "GET",
        "/v2/tasksets",
        json={"items": [{"id": taskset_id, "name": "SheetBench-50"}], "total": 1},
    )
    services.route(
        "api",
        "GET",
        f"/v2/tasksets/{taskset_id}/export",
        json={
            "name": "SheetBench-50",
            "tasks": [
                {"name": "sum-a", "env": "sheets", "scenario": "sum", "args": {"cell": "A1"}},
                {
                    "name": "sum-b",
                    "env": "sheets",
                    "scenario": "sum",
                    "columns": {"hard": True},
                    "agent_config": {
                        "system_prompt": "Be brief.",
                        "timeout_seconds": 45,
                        "max_steps": 5,
                    },
                },
            ],
        },
    )

    loaded = Taskset.from_api(reference)

    assert (loaded.name, loaded.taskset_id) == ("SheetBench-50", taskset_id)
    looked_up = [r.query.get("name") for r in services.requests("api", "GET", "/v2/tasksets")]
    assert looked_up == ([] if reference == taskset_id else [[reference]])
    assert [
        (row.slug, row.env, row.id, row.args) for row in loaded if isinstance(row, HudTask)
    ] == [
        ("sum-a", "sheets", "sum", {"cell": "A1"}),
        ("sum-b", "sheets", "sum", {}),
    ]
    config = loaded["sum-b"].agent_config
    assert config is not None
    assert config.model_dump() == {"system_prompt": "Be brief.", "max_steps": 5}
    assert (loaded["sum-a"].timeout, loaded["sum-b"].timeout) == (None, 45)


@pytest.mark.parametrize(
    ("held", "error"),
    [
        ([], "taskset not found: SheetBench-50"),
        (
            [
                {"id": "eeeeeeee-0000-4000-8000-000000000001", "name": "SheetBench-50"},
                {"id": "eeeeeeee-0000-4000-8000-000000000002", "name": "SheetBench-50"},
            ],
            "pass the taskset id instead",
        ),
    ],
    ids=["missing", "ambiguous"],
)
def test_a_platform_taskset_name_that_names_no_single_taskset_does_not_load(
    held: list[dict[str, str]], error: str, services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("api", "GET", "/v2/tasksets", json={"items": held, "total": len(held)})

    with pytest.raises(ValueError, match=error):
        Taskset.from_api("SheetBench-50")
    assert services.requests("api", "GET", "/v2/tasksets/{id}/export") == []


def test_a_platform_taskset_id_the_platform_does_not_hold_does_not_load(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    taskset_id = "eeeeeeee-0000-4000-8000-000000000009"
    services.route(
        "api", "GET", f"/v2/tasksets/{taskset_id}/export", status=404, json={"detail": "gone"}
    )

    with pytest.raises(ValueError, match=f"taskset not found: {taskset_id}"):
        Taskset.from_api(taskset_id)


async def test_each_row_runs_group_times_in_task_major_order_under_one_job() -> None:
    env = Environment("sums")

    @env.template()
    async def add(a: int, b: int):
        answer = yield f"{a}+{b}"
        yield 1.0 if answer == str(a + b) else 0.0

    class Adds(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            a, b = prompt.split("+")
            run.trace.content = str(int(a) + int(b))

    first, second = add(a=1, b=2), add(a=3, b=4)
    job = await Taskset("sums", [first, second]).run(Adds(), runtime=LocalRuntime(env), group=3)

    assert [trace.slug for trace in job.traces] == [first.slug] * 3 + [second.slug] * 3
    assert [trace.reward for trace in job.traces] == [1.0] * 6
    assert {trace.job_id for trace in job.traces} == {job.id}
    assert [len(job.results[row.slug]) for row in (first, second)] == [3, 3]
    groups = [{trace.group_id for trace in job.results[row.slug]} for row in (first, second)]
    assert [len(group) for group in groups] == [1, 1] and groups[0] != groups[1]


@pytest.mark.parametrize(("max_concurrent", "peak"), [(None, 6), (2, 2)])
async def test_every_rollout_gets_its_own_env_and_max_concurrent_bounds_them(
    max_concurrent: int | None, peak: int
) -> None:
    started = []

    def build(task: Task) -> Environment:
        env = Environment("sums")

        @env.initialize
        async def up() -> None:
            started.append(task.slug)

        @env.template()
        async def add(a: int, b: int):
            yield f"{a}+{b}"
            yield 1.0

        return env

    live = [0]
    seen = []

    class Overlaps(Agent):
        async def __call__(self, run: Run) -> None:
            live[0] += 1
            await eventually(lambda: live[0] >= peak)
            await asyncio.sleep(0.05)
            seen.append(live[0])
            live[0] -= 1

    rows = [HudTask(env="sums", id="add", args={"a": a, "b": 1}) for a in (1, 2)]
    await Taskset("sums", rows).run(
        Overlaps(), runtime=LocalRuntime(build), group=3, max_concurrent=max_concurrent
    )

    assert (len(started), max(seen)) == (6, peak)


async def test_rollouts_on_one_live_environment_wait_their_turn_past_the_ready_timeout() -> None:
    env = Environment("shared")
    live = []

    @env.template()
    async def wait():
        live.append(1)
        assert sum(live) == 1
        yield "go"
        live.append(-1)
        yield 1.0

    class Pauses(Agent):
        async def __call__(self, run: Run) -> None:
            await asyncio.sleep(0.6)

    row = wait()
    runtime = LocalRuntime(env, ready_timeout=1)
    job = await Taskset(row.slug, [row]).run(Pauses(), runtime=runtime, group=3)

    assert [trace.reward for trace in job.traces] == [1.0] * 3


async def test_a_jobs_reward_averages_its_graded_runs_and_its_errors_are_the_rest() -> None:
    env = Environment("mixed")

    @env.template()
    async def check():
        answer = yield "say yes"
        yield 1.0 if answer == "yes" else 0.0

    @env.template()
    async def grade_raises():
        yield "go"
        raise RuntimeError("grader exploded")
        yield 0.0

    class AnswersThenWaits(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"
            await asyncio.sleep(30)

    rows = [
        HudTask(env="mixed", id="check", slug="timed-out-after-answering"),
        HudTask(env="mixed", id="grade_raises", slug="grader-raised"),
    ]
    job = await Taskset("mixed", rows).run(
        AnswersThenWaits(), runtime=LocalRuntime(env), agent_timeout=0.3
    )

    assert {trace.slug: trace.reward for trace in job.traces} == {
        "timed-out-after-answering": 1.0,
        "grader-raised": None,
    }
    assert ([trace.slug for trace in job.errors], job.reward) == (["grader-raised"], 1.0)


async def test_cancelling_a_run_cancels_every_rollout_and_stops_their_envs() -> None:
    events = []

    def build(task: Task) -> Environment:
        env = Environment("sums")

        @env.shutdown
        async def down() -> None:
            events.append("stopped")

        @env.template()
        async def add(a: int, b: int):
            answer = yield f"{a}+{b}"
            events.append(f"graded {answer}")
            yield 1.0

        return env

    prompted = []

    class Waits(Agent):
        async def __call__(self, run: Run, prompt: str) -> None:
            prompted.append(prompt)
            await asyncio.sleep(30)

    rows = [HudTask(env="sums", id="add", args={"a": a, "b": 1}) for a in (1, 2)]
    pending = asyncio.create_task(
        Taskset("sums", rows).run(Waits(), runtime=LocalRuntime(build), group=2)
    )
    await eventually(lambda: len(prompted) == 4)
    pending.cancel()

    with pytest.raises(asyncio.CancelledError):
        await pending
    await eventually(lambda: events == ["stopped"] * 4)
