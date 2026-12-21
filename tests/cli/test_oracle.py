from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests.conftest import steps

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud

TASKS_PY = r"""
import shutil
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from fastmcp import FastMCP

from hud import Environment
from tests.fixtures.asgi import mcp_server

BOOTED = Path(__file__).parent / "booted"
ROOT = Path(tempfile.mkdtemp(prefix="hud-oracle-notes-"))
NOTES = ROOT / "notes.txt"

notes = Environment("notes")
notes.workspace(ROOT, guest_path=str(ROOT))


@notes.initialize
async def mark_booted() -> None:
    BOOTED.touch()


@notes.shutdown
async def remove_root() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)


@notes.template()
async def fix_the_file():
    NOTES.write_text("one\ntwo\nthree\n")
    yield f"Change the line 'two' in {NOTES} to '2'."
    yield 1.0 if NOTES.read_text() == "one\n2\nthree\n" else 0.0


@notes.template()
async def guess(secret: str):
    answer = yield "Guess the secret."
    yield 1.0 if answer == secret else 0.0


@notes.template()
async def prepared(staged: bool = False):
    yield "Do nothing."
    yield 1.0 if staged else 0.0


counter = FastMCP("counter")
state = {"count": 0}


@counter.tool
def add(amount: int) -> dict[str, int]:
    state["count"] += amount
    return {"count": state["count"]}


@counter.tool
def jam() -> None:
    raise ValueError("the counter jammed")


TOOLS_ROOT = Path(tempfile.mkdtemp(prefix="hud-oracle-tools-"))
tools = Environment("tools")
tools.workspace(TOOLS_ROOT, guest_path=str(TOOLS_ROOT))
servers = AsyncExitStack()


@tools.initialize
async def serve_counter() -> None:
    tools.add_capability(await servers.enter_async_context(mcp_server(counter, name="counter")))


@tools.shutdown
async def stop_counter() -> None:
    await servers.aclose()
    shutil.rmtree(TOOLS_ROOT, ignore_errors=True)


@tools.template()
async def count_to(target: int):
    state["count"] = 0
    yield f"Call add until the count is {target}."
    yield 1.0 if state["count"] == target else 0.0


@tools.template()
async def count_and_report(target: int):
    state["count"] = 0
    answer = yield f"Call add until the count is {target}, then answer the count."
    yield 1.0 if state["count"] == target and answer == str(target) else 0.0


TWIN_ROOT = Path(tempfile.mkdtemp(prefix="hud-oracle-twin-"))
twin = Environment("twin")
twin.workspace(TWIN_ROOT / "a", guest_path=str(TWIN_ROOT / "a"))
twin.workspace(TWIN_ROOT / "b", name="spare", guest_path=str(TWIN_ROOT / "b"))


@twin.template()
async def anything():
    yield "Do anything."
    yield 1.0


def solved(task, slug, *rows):
    task.slug = slug
    task.validation = list(rows)
    return task


def solution(*steps, **fields):
    return {"kind": "solution", "steps": list(steps), **fields}


UNMARKED = {"type": "exact", "value": "not the answer"}
WRITE_ONE = {"kind": "ssh", "command": "printf 'one\\n' > notes.txt"}
APPEND_REST = {
    "kind": "ssh",
    "command": "printf '%s\\nthree\\n' \"$LINE\" >> notes.txt",
    "env": {"LINE": "${ORACLE_LINE:-2}"},
}
FIX = {"kind": "ssh", "command": "printf 'one\\n2\\nthree\\n' > notes.txt"}

tasks = [
    solved(fix_the_file(), "ssh", UNMARKED, solution(WRITE_ONE, APPEND_REST)),
    solved(
        count_to(target=5),
        "mcp",
        solution(
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 2}},
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 3}},
        ),
    ),
    solved(
        fix_the_file(),
        "failing-command",
        solution({"kind": "ssh", "command": "echo solver-gave-up >&2; exit 3"}, FIX),
    ),
    solved(
        count_to(target=5),
        "failing-tool",
        solution(
            {"kind": "mcp", "tool": "jam"},
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 5}},
        ),
    ),
    solved(guess(secret="hunter2"), "answer", {"kind": "solution", "answer": "hunter2"}),
    solved(guess(secret="hunter2"), "wrong-answer", {"kind": "solution", "answer": "nope"}),
    solved(
        prepared(),
        "setup-args",
        {"kind": "solution", "answer": "done", "setup_args": {"staged": True}},
    ),
    solved(
        count_and_report(target=5),
        "steps-and-answer",
        solution(
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 2}},
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 3}},
            answer="5",
        ),
    ),
    solved(fix_the_file(), "unsolved", UNMARKED),
    solved(fix_the_file(), "empty", {"kind": "solution"}),
    solved(fix_the_file(), "malformed", UNMARKED, solution({"kind": "ssh"})),
    solved(fix_the_file(), "two-solutions", solution(FIX), solution(FIX)),
    solved(
        fix_the_file(),
        "no-mcp",
        solution(FIX, {"kind": "mcp", "tool": "add", "arguments": {"amount": 1}}),
    ),
    solved(anything(), "two-shells", solution({"kind": "ssh", "command": "true"})),
]
"""


def oracle(hud: Hud, traces: Path, *slugs: str) -> dict[str, dict[str, Any]]:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    result = hud(
        "eval",
        "tasks.py",
        "oracle",
        "--task-ids",
        ",".join(slugs),
        "--yes",
        "--json",
        env={"HUD_TRACE_DIR": str(traces)},
    )
    runs = {run["slug"]: run for run in result.json["runs"]}
    assert sorted(runs) == sorted(slugs), str(result)
    return runs


def tool_calls(run: dict[str, Any], traces: Path) -> list[tuple[str, dict[str, Any]]]:
    return [
        (step["call"]["name"], step["call"]["arguments"])
        for step in steps(run["trace_id"], traces)
        if step.get("call") is not None
    ]


def test_the_oracle_runs_each_step_in_order_and_scores_its_solution(
    hud: Hud, tmp_path: Path
) -> None:
    runs = oracle(hud, tmp_path, "ssh", "mcp")

    for run in runs.values():
        assert (run["reward"], run["is_error"], run["trace_error"]) == (1.0, False, None)
    assert tool_calls(runs["ssh"], tmp_path) == [
        ("ssh", {"command": "printf 'one\\n' > notes.txt", "env": {}, "files": []}),
        (
            "ssh",
            {
                "command": "printf '%s\\nthree\\n' \"$LINE\" >> notes.txt",
                "env": {"LINE": "${ORACLE_LINE:-2}"},
                "files": [],
            },
        ),
    ]
    assert tool_calls(runs["mcp"], tmp_path) == [("add", {"amount": 2}), ("add", {"amount": 3})]
    assert (hud.cwd / "booted").exists()


def test_the_solutions_answer_is_graded_after_its_steps(hud: Hud, tmp_path: Path) -> None:
    runs = oracle(hud, tmp_path, "answer", "wrong-answer", "steps-and-answer")

    rewards = {slug: (run["reward"], run["trace_error"]) for slug, run in runs.items()}
    assert rewards == {
        "answer": (1.0, None),
        "wrong-answer": (0.0, None),
        "steps-and-answer": (1.0, None),
    }
    assert tool_calls(runs["answer"], tmp_path) == []


def test_only_the_oracle_starts_the_task_with_its_solutions_setup_args(
    hud: Hud, tmp_path: Path
) -> None:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    rewards: dict[str, Any] = {}
    for agent in ("oracle", "noop"):
        result = hud(
            "eval",
            "tasks.py",
            agent,
            "--task-ids",
            "setup-args",
            "--yes",
            "--json",
            env={"HUD_TRACE_DIR": str(tmp_path)},
        )
        (run,) = result.json["runs"]
        rewards[agent] = (run["reward"], run["trace_error"])

    assert rewards == {"oracle": (1.0, None), "noop": (0.0, None)}


def test_env_values_reach_the_command(hud: Hud, tmp_path: Path) -> None:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    result = hud(
        "eval",
        "tasks.py",
        "oracle",
        "--task-ids",
        "ssh",
        "--yes",
        "--json",
        env={"ORACLE_LINE": "3", "HUD_TRACE_DIR": str(tmp_path)},
    )

    (run,) = result.json["runs"]
    assert (run["reward"], run["trace_error"]) == (0.0, None)


@pytest.mark.parametrize(
    ("slug", "outcome", "output"),
    [
        pytest.param("failing-command", "exited with 3", "solver-gave-up", id="non-zero-exit"),
        pytest.param("failing-tool", "failed", "the counter jammed", id="mcp-is-error"),
    ],
)
def test_a_failing_step_fails_the_run_with_its_output_and_runs_no_later_step(
    hud: Hud, tmp_path: Path, slug: str, outcome: str, output: str
) -> None:
    run = oracle(hud, tmp_path, slug)[slug]

    assert run["reward"] == 0.0
    assert run["trace_error"].startswith("[agent loop] RuntimeError: solution step 1 ")
    assert f") {outcome}: " in run["trace_error"]
    assert output in run["trace_error"]
    assert len(tool_calls(run, tmp_path)) == 1


def test_a_task_without_one_valid_solution_fails_before_its_environment_starts(
    hud: Hud, tmp_path: Path
) -> None:
    runs = oracle(hud, tmp_path, "unsolved", "empty", "malformed", "two-solutions")

    errors = {slug: run["trace_error"] for slug, run in runs.items()}
    assert errors["unsolved"].startswith(
        "[provisioning] ValueError: task 'unsolved' has no reference solution"
    )
    assert errors["empty"].startswith(
        "[provisioning] ValueError: task 'empty' validation row 0 is marked"
    )
    assert "a solution needs steps or an answer" in errors["empty"]
    assert errors["malformed"].startswith(
        "[provisioning] ValueError: task 'malformed' validation row 1 is marked"
    )
    assert errors["two-solutions"].startswith(
        "[provisioning] ValueError: task 'two-solutions' has 2 solution rows; a task has one"
    )
    assert all(run["is_error"] for run in runs.values())
    assert not (hud.cwd / "booted").exists()


@pytest.mark.parametrize(
    ("slug", "error"),
    [
        pytest.param(
            "no-mcp",
            "the solution's mcp steps need exactly one mcp capability; the environment "
            "publishes none",
            id="missing",
        ),
        pytest.param(
            "two-shells",
            "the solution's ssh steps need exactly one ssh capability; the environment "
            "publishes shell, spare",
            id="published-twice",
        ),
    ],
)
def test_a_step_kind_without_exactly_one_capability_fails_before_any_step_runs(
    hud: Hud, tmp_path: Path, slug: str, error: str
) -> None:
    run = oracle(hud, tmp_path, slug)[slug]

    assert error in run["trace_error"]
    assert tool_calls(run, tmp_path) == []
