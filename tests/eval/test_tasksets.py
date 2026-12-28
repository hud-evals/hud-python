from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

import pytest

from hud import Agent, Environment, HudTask, Task, Taskset
from hud.runtimes import LocalRuntime
from hud.types import Action, Capability, ComposeProject, RuntimeConfig, Solution, Volume
from tests.conftest import eventually
from tests.fixtures.formats import Quiz

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_a_taskset_written_to_a_data_file_reads_back_row_for_row(
    suffix: str, tmp_path: Path
) -> None:
    project = tmp_path / "repo" / "project"
    project.mkdir(parents=True)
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
                compose=ComposeProject(root=project, file="app/compose.yaml", service_access=True)
            ),
        ),
    ]

    written = Taskset("demo", rows).to_file(tmp_path / "repo" / "out" / f"tasks{suffix}")
    loaded = Taskset.from_file(written, HudTask)
    (tmp_path / "repo").rename(tmp_path / "moved")
    *_, moved = Taskset.from_file(tmp_path / "moved" / "out" / f"tasks{suffix}", HudTask)

    assert loaded.name == "tasks"
    assert [row.model_dump() for row in loaded] == [row.model_dump() for row in rows]
    provided = RuntimeConfig(volumes=[Volume(name="data", path="/data")])
    assert provided.with_overrides(loaded["one-plus-one"].runtime_config).volumes is None
    assert moved.runtime_config is not None
    assert moved.runtime_config.compose is not None
    assert moved.runtime_config.compose.root == tmp_path / "moved" / "project"


def test_a_data_file_holds_rows_of_the_class_it_is_given(tmp_path: Path) -> None:
    rows = [Quiz(slug="capital", question="Capital of France?", expected="Paris")]
    written = Taskset("quiz", rows).to_file(tmp_path / "quiz.json")

    assert list(Taskset.from_file(written, Quiz)) == rows
    with pytest.raises(ValueError, match=r"quiz\.json: .*HudTask"):
        Taskset.from_file(written)


class Move(Action):
    protocol: Literal["robot"] = "robot"
    to: str


class ArmTask(HudTask, frozen=True):
    solution: Solution[Move] | None = None  # ty: ignore[incompatible-attribute-override]


class Arm(Agent):
    async def __call__(self, run: Run, solution: Solution[Move]) -> None:
        run.trace.content = " ".join(f"{move.capability}:{move.to}" for move in solution.actions)


async def test_a_row_class_gives_its_solutions_an_action_of_its_own(tmp_path: Path) -> None:
    arm = Capability(name="arm", protocol="robot", url="ws://127.0.0.1:9")
    env = Environment("lab", capabilities=[arm])

    @env.template()
    async def reach():
        yield float((yield "Reach the shelf.") == "arm:shelf")

    row = ArmTask(env="lab", id="reach", solution=Solution(actions=[Move(to="shelf")]))
    written = Taskset("reach", [row]).to_file(tmp_path / "reach.json")

    job = await Taskset.from_file(written, ArmTask).run(Arm(), runtime=LocalRuntime(env))

    assert job.reward == 1.0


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
        Taskset.from_file(source, HudTask)


def test_a_python_source_holds_what_its_tasks_variable_lists(tmp_path: Path) -> None:
    (tmp_path / "tasks.py").write_text(SOURCE)

    loaded = Taskset.from_file(tmp_path / "tasks.py", HudTask)

    assert loaded.name == "tasks"
    assert sorted(row.args["n"] for row in loaded) == [2, 3]


@pytest.mark.parametrize(
    "listed", ["rows = [solve(n=1)]", "tasks = solve(n=1)", "tasks = ['solve']"]
)
def test_a_python_source_without_a_task_list_is_refused(tmp_path: Path, listed: str) -> None:
    (tmp_path / "tasks.py").write_text(SOURCE.partition("unlisted")[0] + listed)

    with pytest.raises(ValueError, match=r"tasks\.py"):
        Taskset.from_file(tmp_path / "tasks.py")


def test_a_python_source_that_lists_a_taskset_keeps_its_name_and_id(tmp_path: Path) -> None:
    (tmp_path / "tasks.py").write_text(
        f'{SOURCE}tasks = Taskset("sums", [solve(n=4)], taskset_id="sums-id")\n'
    )

    loaded = Taskset.from_file(tmp_path / "tasks.py")

    assert (loaded.name, loaded.taskset_id, len(loaded)) == ("sums", "sums-id", 1)


def test_a_python_source_of_another_row_class_is_refused(
    tmp_path: Path,
) -> None:
    (tmp_path / "tasks.py").write_text(SOURCE)

    with pytest.raises(ValueError, match=r"tasks\.py: .*Quiz.*HudTask"):
        Taskset.from_file(tmp_path / "tasks.py", Quiz)


def test_a_directory_holds_the_tasks_of_every_source_in_it(tmp_path: Path) -> None:
    root = tmp_path / "suite"
    root.mkdir()
    (root / "first.py").write_text(SOURCE)
    (root / "second.py").write_text(f'{SOURCE}tasks = Taskset("inner", [solve(n=4)])\n')
    (root / "conftest.py").write_text("raise RuntimeError('not a task source')\n")

    loaded = Taskset.from_file(root)

    assert loaded.name == "suite"
    assert sorted(row.args["n"] for row in loaded if isinstance(row, HudTask)) == [2, 3, 4]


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
