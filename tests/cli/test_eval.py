from __future__ import annotations

import json
import shlex
import signal
import time
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest

from tests.conftest import Hud
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from tests.fixtures.services import FakeServices, Request

TASKS = (
    'from hud import Environment\nenv = Environment("demo")\n'
    '@env.template(id="solve")\nasync def solve():\n'
    '    yield "solve"\n    yield 1.0\n'
    "tasks = [solve()]\n"
)


@pytest.fixture
def tasks(hud: Hud) -> Path:
    path = hud.cwd / "tasks.py"
    path.write_text(TASKS)
    return path


def platform_taskset(services: FakeServices) -> None:
    taskset_id = "eeeeeeee-0000-4000-8000-000000000001"
    items = [{"id": taskset_id, "name": "My Tasks"}]
    row = {"name": "one", "env": "demo", "scenario": "solve"}
    services.route("api", "GET", "/v2/tasksets", json={"items": items, "total": 1})
    services.route(
        "api",
        "GET",
        f"/v2/tasksets/{taskset_id}/export",
        json={"name": "My Tasks", "tasks": [row]},
    )


def hosted_runs(
    services: FakeServices, endings: Mapping[str, dict[str, Any] | None] | None = None
) -> None:
    """A platform where each slug's run ends as ``endings`` says; it refuses one with ``None``."""
    graded = {"status": "completed", "reward": 0.5}
    traces: dict[str, dict[str, Any]] = {}

    def submit(request: Request) -> Reply:
        ending = (endings or {}).get(request.json["slug"], graded)
        if ending is None:
            return Reply(status=400, json={"detail": "no such environment"})
        trace_id = request.json["trace_id"]
        traces[trace_id] = {"id": trace_id, **ending}
        return Reply(status=201, json={"status": "queued"})

    def listing(_: Request) -> Reply:
        return Reply(json={"items": list(traces.values()), "total": len(traces)})

    services.route("api", "POST", "/v2/trace/job/{id}/enter", json={"status": "created"})
    services.route("api", "POST", "/v2/rollouts/submit", handler=submit)
    services.route("api", "GET", "/v2/jobs/{id}/traces", handler=listing)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["My Tasks", "pi"], id="a-platform-taskset"),
        pytest.param(["tasks.py", "pi", "--runtime", "hosted"], id="a-tasks-file-when-asked"),
    ],
)
def test_eval_runs_on_the_platform_and_reports_its_grade(
    hud: Hud, signed_in: FakeServices, tasks: Path, argv: list[str]
) -> None:
    platform_taskset(signed_in)
    hosted_runs(signed_in)

    result = hud("eval", *argv, "--yes", "--json")

    assert (result.exit_code, result.json["mean_reward"]) == (0, 0.5), result
    assert len(signed_in.requests("api", "POST", "/v2/rollouts/submit")) == 1


def test_eval_submits_the_row_with_the_agent_it_configures(
    hud: Hud, signed_in: FakeServices
) -> None:
    row = {
        "env": "sums",
        "id": "add",
        "args": {"a": 1, "b": 2},
        "timeout": 45.0,
        "agent_config": {"model": "row-model", "system_prompt": "Be brief."},
        "solution": {"actions": [{"protocol": "mqtt", "topic": "door"}]},
        "runtime_config": {"compose": {"root": "."}},
        "verifier": {"env": "judge", "id": "verify", "runtime_config": {"image": "judge:1"}},
    }
    (hud.cwd / "tasks.json").write_text(json.dumps([row]))
    hosted_runs(signed_in)

    argv = ["-m", "m", "-c", "system_prompt=Cite files.", "--max-concurrent", "2"]
    result = hud("eval", "tasks.json", "pi", *argv, "--runtime", "hosted", "--yes", "--json")

    (run,) = result.json["runs"]
    (body,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    assert (UUID(body["job_id"]), UUID(body["trace_id"])) == (
        UUID(result.json["job_id"]),
        UUID(run["trace_id"]),
    )
    (job,) = signed_in.bodies("api", "POST", "/v2/trace/job/{id}/enter")
    assert job["max_concurrent"] == 2
    assert (body["env"], body["task"], body["args"]) == ("sums", "add", {"a": 1, "b": 2})
    config = body["agent"]["config"]
    assert (config["model"], body["timeout_seconds"]) == ("row-model", 45.0)
    assert config["system_prompt"] == "Cite files.\n\nBe brief."
    assert body["runtime_config"]["compose"]["file"] == "compose.yaml"
    assert (body["verifier"]["env"], body["verifier"]["runtime_config"]) == (
        "judge",
        {"image": "judge:1"},
    )


@pytest.mark.parametrize(
    ("argv", "sent", "config"),
    [
        (
            ["codex", "-c", "sandbox=read-only"],
            "CodexCLIAgent",
            {"sandbox": "read-only"},
        ),
        (
            ["pi", "-m", "c", "-c", 'completion_kwargs={"temperature": 0.2}'],
            "PiAgent",
            {"model": "c", "completion_kwargs": {"temperature": 0.2}},
        ),
    ],
    ids=["codex", "pi"],
)
def test_eval_submits_the_agents_type_and_its_settings(
    hud: Hud,
    signed_in: FakeServices,
    argv: list[str],
    sent: str,
    config: dict[str, Any],
) -> None:
    row = {"env": "sums", "id": "add"}
    (hud.cwd / "tasks.json").write_text(json.dumps([row]))
    hosted_runs(signed_in)

    result = hud("eval", "tasks.json", *argv, "--runtime", "hosted", "--yes", "--json")

    assert result.exit_code == 0, result
    (body,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    assert body["agent"]["type"] == sent
    assert config.items() <= body["agent"]["config"].items()


def test_each_run_reports_what_the_platform_recorded(hud: Hud, signed_in: FakeServices) -> None:
    endings = {
        "graded": {"status": "completed", "reward": 0.5},
        "ungraded": {"status": "completed", "reward": 0.0, "grade_error": "tests missing"},
        "errored": {"status": "error", "error": "env exploded"},
        "cancelled": {"status": "cancelled"},
        "refused": None,
    }
    rows = [{"env": "sums", "id": "add", "slug": slug} for slug in endings]
    (hud.cwd / "tasks.json").write_text(json.dumps(rows))
    hosted_runs(signed_in, endings)

    result = hud("eval", "tasks.json", "pi", "--runtime", "hosted", "--all", "--yes", "--json")

    assert (result.exit_code, result.json["mean_reward"]) == (0, 0.5), result
    runs = {run["slug"]: run for run in result.json["runs"]}
    assert [slug for slug, run in runs.items() if not run["is_error"]] == ["graded"]
    for slug, error in {
        "ungraded": "tests missing",
        "errored": "env exploded",
        "refused": "no such environment",
    }.items():
        assert error in runs[slug]["trace_error"], slug


def test_a_failed_read_of_the_job_loses_no_result(
    hud: Hud, signed_in: FakeServices, tasks: Path
) -> None:
    hosted_runs(signed_in)
    path = "/v2/jobs/{id}/traces"

    def failing_once(_: Request) -> Reply:
        (run,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
        if len(signed_in.requests("api", "GET", path)) == 1:
            return Reply(status=500, json={"detail": "try later"})
        ended = {"id": run["trace_id"], "status": "completed", "reward": 0.5}
        return Reply(json={"items": [ended], "total": 1})

    signed_in.route("api", "GET", path, handler=failing_once)

    result = hud("eval", "tasks.py", "pi", "--runtime", "hosted", "--yes", "--json")

    assert (result.exit_code, result.json["mean_reward"]) == (0, 0.5), result


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["tasks.py", "pi"], id="a-tasks-file"),
        pytest.param(["tasks.py", "pi", "--runtime", "docker"], id="another-placement"),
        pytest.param(["My Tasks", "pi", "--runtime", "hud"], id="a-platform-taskset"),
    ],
)
def test_eval_starts_nothing_off_the_platform(
    hud: Hud, signed_in: FakeServices, tasks: Path, argv: list[str]
) -> None:
    result = hud("eval", *argv, "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert signed_in.requests("api", "POST") == []


@pytest.mark.parametrize("argv", [["tasks.py", "none"], [".", "none", "--runtime", "local"]])
def test_the_local_command_eval_suggests_runs_the_same_source(
    hud: Hud, tasks: Path, argv: list[str]
) -> None:
    refused = hud("eval", *argv, "--json")

    _, _, command = refused.json["message"].partition("python -m hud.eval ")
    result = Hud(hud.cwd, module="hud.eval")(*shlex.split(command))

    assert (refused.exit_code, result.exit_code) == (2, 0), result


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["claude-sonnet-4-6"], "--model"),
        (["claude", "-c", "nope=1"], "nope"),
        (["claude", "-m", "a", "-c", "model=b"], "model"),
        (["oracle"], "hud sync tasks"),
        (["claude", "--agent-timeout", "-1"], "timeout"),
    ],
    ids=[
        "a-model-in-place-of-the-agent",
        "an-unknown-setting",
        "two-models",
        "an-oracle-off-a-platform-taskset",
        "a-negative-timeout",
    ],
)
def test_a_hosted_dry_run_refuses_what_the_run_would_refuse(
    hud: Hud, tasks: Path, argv: list[str], named: str
) -> None:
    result = hud("eval", "tasks.py", *argv, "--runtime", "hosted", "--dry-run")

    assert result.exit_code == 2, result
    assert named in result.stderr


def test_a_dry_run_without_an_agent_lists_the_tasks(hud: Hud, tasks: Path) -> None:
    result = hud("eval", "tasks.py", "--runtime", "hosted", "--dry-run", "--json")

    assert result.exit_code == 0, result
    assert [task["id"] for task in result.json["tasks"]] == ["solve"]


def test_interrupting_a_hosted_eval_cancels_its_job(hud: Hud, signed_in: FakeServices) -> None:
    row = {"env": "demo", "id": "solve", "slug": "one"}
    (hud.cwd / "tasks.json").write_text(json.dumps([row]))
    hosted_runs(signed_in, {"one": {"status": "running"}})
    signed_in.route("api", "POST", "/v2/rollouts/cancel_job", json={"cancelled": 1})
    process = hud.start("eval", "tasks.json", "pi", "--runtime", "hosted", "--yes")

    deadline = time.monotonic() + 60
    while not signed_in.requests("api", "GET", "/v2/jobs/{id}/traces"):
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, "hud eval never followed its job"
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    _, stderr = process.communicate(timeout=30)

    (submitted,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    (cancelled,) = signed_in.bodies("api", "POST", "/v2/rollouts/cancel_job")
    assert process.returncode == 130
    assert cancelled["job_id"] == submitted["job_id"]
    assert f"/jobs/{submitted['job_id']}" in stderr


def test_eval_stops_before_submitting_when_signed_out(
    hud: Hud, services: FakeServices, tasks: Path
) -> None:
    result = hud("eval", "tasks.py", "none", "--runtime", "hosted", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (1, "permission_denied"), result
    assert services.requests("api") == []
