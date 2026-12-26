from __future__ import annotations

import json
import signal
import time
from threading import Event, Thread
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest

from tests.conftest import write_files
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud, HudEnv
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
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "completed", "reward": 0.5})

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
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "completed", "reward": 0.5})

    argv = ["-m", "m", "-c", "system_prompt=Cite files.", "--runtime", "hosted", "--yes", "--json"]
    result = hud("eval", "tasks.json", "pi", *argv)

    (run,) = result.json["runs"]
    (body,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    assert (UUID(body["job_id"]), UUID(body["trace_id"])) == (
        UUID(result.json["job_id"]),
        UUID(run["trace_id"]),
    )
    assert (body["env"], body["task"], body["args"]) == ("sums", "add", {"a": 1, "b": 2})
    config = body["agent"]["config"]
    assert (config["model"], config["timeout_seconds"]) == ("row-model", 45.0)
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
            ["claude", "-m", "a", "-c", "permission_mode=plan"],
            "claude_cli",
            {"model": "a", "permission_mode": "plan"},
        ),
        (["openai", "-m", "b", "-c", "sandbox=read-only"], "codex_cli", {"sandbox": "read-only"}),
        (
            ["openai_compatible", "-m", "c", "-c", 'completion_kwargs={"temperature": 0.2}'],
            "pi",
            {"model": "c", "completion_kwargs": {"temperature": 0.2}},
        ),
        (["none"], "none", {}),
        (["oracle"], "oracle", {}),
    ],
    ids=["claude", "openai", "openai-compatible", "none", "oracle"],
)
def test_eval_submits_the_agents_type_and_its_settings(
    hud: Hud,
    signed_in: FakeServices,
    argv: list[str],
    sent: str,
    config: dict[str, Any],
) -> None:
    row = {"env": "sums", "id": "add", "solution": {"answer": "5"}}
    (hud.cwd / "tasks.json").write_text(json.dumps([row]))
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "completed", "reward": 1.0})

    result = hud("eval", "tasks.json", *argv, "--runtime", "hosted", "--yes", "--json")

    assert result.exit_code == 0, result
    (body,) = signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    assert body["agent"]["type"] == sent
    assert config.items() <= body["agent"]["config"].items()


ENDINGS: dict[str, tuple[dict[str, Any], float | None, str | None]] = {
    "evaluated": (
        {"status": "completed", "reward": 0.5, "evaluation_result": {"score": 0.5}},
        0.5,
        None,
    ),
    "mistyped-evaluation": (
        {
            "status": "completed",
            "reward": 0.5,
            "evaluation_result": {"score": 0.5, "info": None, "content": {"from": "a dict"}},
        },
        None,
        "valid dictionary",
    ),
    "boolean-score": (
        {"status": "completed", "reward": 1.0, "evaluation_result": {"score": True}},
        None,
        "valid number",
    ),
    "error-grade-from-an-older-sdk": (
        {
            "status": "completed",
            "reward": 0.0,
            "evaluation_result": {"score": 0.0, "isError": True, "content": "tests missing"},
        },
        None,
        "could not be graded: tests missing",
    ),
    "errored": ({"status": "error", "error": "env exploded"}, None, "env exploded"),
    "errored-but-graded": (
        {"status": "error", "reward": 0.75, "error": "agent exploded"},
        0.75,
        "agent exploded",
    ),
    "cancelled": ({"status": "cancelled", "reward": None}, None, None),
    "completed-without-a-reward": ({"status": "completed"}, None, None),
}


def test_the_trace_the_platform_ends_with_is_the_runs_outcome(
    hud: Hud, signed_in: FakeServices
) -> None:
    rows = [{"env": "sums", "id": "add", "slug": slug} for slug in ENDINGS]
    (hud.cwd / "tasks.json").write_text(json.dumps(rows))
    slugs: dict[str, str] = {}

    def submit(request: Request) -> Reply:
        slugs[request.json["trace_id"]] = request.json["slug"]
        return Reply(json={"status": "queued"})

    def state(request: Request) -> Reply:
        return Reply(json=ENDINGS[slugs[request.params["id"]]][0])

    signed_in.route("api", "POST", "/v2/rollouts/submit", handler=submit)
    signed_in.route("api", "GET", "/v2/trace/{id}", handler=state)

    result = hud("eval", "tasks.json", "pi", "--runtime", "hosted", "--all", "--yes", "--json")

    assert result.exit_code == 0, result
    runs = {run["slug"]: run for run in result.json["runs"]}
    assert runs.keys() == ENDINGS.keys()
    for slug, (_, reward, error) in ENDINGS.items():
        assert (runs[slug]["reward"], runs[slug]["is_error"]) == (reward, reward is None), slug
        assert (error or "") in (runs[slug]["trace_error"] or ""), slug
        assert (runs[slug]["trace_error"] is None) == (error is None), slug


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["tasks.py", "pi"], id="a-tasks-file"),
        pytest.param(["tasks.py", "pi", "--runtime", "local"], id="the-local-placement"),
        pytest.param(["My Tasks", "pi", "--runtime", "hud"], id="another-placement"),
    ],
)
def test_eval_starts_nothing_off_the_platform(
    hud: Hud, signed_in: FakeServices, tasks: Path, argv: list[str]
) -> None:
    result = hud("eval", *argv, "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert signed_in.requests("api", "POST") == []


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["pi", "-m", "a", "-c", "model=b"], id="flag-and-config"),
        pytest.param(["glm-5.2", "-m", "a"], id="agent-and-flag"),
        pytest.param(["glm-5.2", "-c", "pi.model=a"], id="agent-and-config"),
    ],
)
def test_eval_refuses_two_models(
    hud: Hud, signed_in: FakeServices, tasks: Path, argv: list[str]
) -> None:
    glm = {"id": "glm-id", "model_name": "glm-5.2", "sdk_agent_type": "pi"}
    signed_in.route("api", "GET", "/v2/models", json={"items": [glm], "total": 1})

    result = hud("eval", "tasks.py", *argv, "--runtime", "hosted", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert signed_in.requests("api", "POST") == []


def test_eval_without_an_agent_accepts_a_model_flag_beside_one_agents_model(
    hud: Hud, signed_in: FakeServices, tasks: Path
) -> None:
    models = ["-m", "a", "-c", "claude.model=b"]

    result = hud("eval", "tasks.py", *models, "--runtime", "hosted", "--dry-run", "--json")

    assert (result.exit_code, result.json["model"]) == (0, "a"), result


@pytest.mark.parametrize("answer", [200, 403], ids=["accepted", "refused"])
def test_interrupting_a_hosted_eval_cancels_every_rollout_on_the_platform(
    hud: Hud, signed_in: FakeServices, tasks: Path, answer: int
) -> None:
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "running"})
    signed_in.route("api", "POST", "/v2/rollouts/cancel", json={}, status=answer)
    process = hud.start("eval", "tasks.py", "pi", "--runtime", "hosted", "--group", "3", "--yes")

    deadline = time.monotonic() + 60
    while len(signed_in.requests("api", "GET", "/v2/trace/{id}")) < 3:
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, "hud eval never polled its rollouts"
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=30)

    submitted = {
        body["trace_id"] for body in signed_in.bodies("api", "POST", "/v2/rollouts/submit")
    }
    cancelled = [
        body["trace_id"] for body in signed_in.bodies("api", "POST", "/v2/rollouts/cancel")
    ]
    assert process.returncode == 130
    assert len(submitted) == 3
    assert sorted(cancelled) == sorted(submitted)


@pytest.mark.parametrize(
    ("verbosity", "reporting"),
    [
        pytest.param([], True, id="default"),
        pytest.param(["-v"], True, id="verbose"),
        pytest.param([], False, id="unreported"),
    ],
)
def test_eval_prints_its_job_link_once_before_hosted_execution_finishes(
    hud: Hud,
    hud_env: HudEnv,
    signed_in: FakeServices,
    tasks: Path,
    verbosity: list[str],
    *,
    reporting: bool,
) -> None:
    hud_env.set(HUD_TELEMETRY_ENABLED=str(int(reporting)), HUD_WEB_URL="https://hud.test")
    signed_in.route("api", "POST", "/v2/trace/job/{id}/enter", json={})
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "running"})
    process = hud.start(
        "eval", "tasks.py", "pi", "--runtime", "hosted", "--yes", "--json", *verbosity
    )
    assert process.stderr is not None
    assert process.stdout is not None
    stderr: list[str] = []
    link_seen = Event()

    def read_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            stderr.append(line)
            if "https://hud.test/jobs/" in line:
                link_seen.set()

    reader = Thread(target=read_stderr)
    reader.start()
    try:
        deadline = time.monotonic() + 60
        while not signed_in.requests("api", "GET", "/v2/trace/{id}"):
            assert process.poll() is None, "hud eval exited before polling its rollout"
            assert time.monotonic() < deadline, "hud eval never polled its rollout"
            time.sleep(0.05)
        if reporting:
            assert link_seen.wait(5), "the running job has no console link"
        else:
            assert not link_seen.is_set()
        assert process.poll() is None
        signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "completed", "reward": 0.5})
        process.wait(timeout=30)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=30)
        reader.join(timeout=10)

    assert not reader.is_alive()
    assert process.returncode == 0, "".join(stderr)
    assert json.loads(process.stdout.read())["mean_reward"] == 0.5
    registrations = signed_in.requests("api", "POST", "/v2/trace/job/{id}/enter")
    assert len(registrations) == int(reporting)
    if reporting:
        job_id = UUID(registrations[0].path.split("/")[-2])
        assert "".join(stderr).count(f"https://hud.test/jobs/{job_id}") == 1
    else:
        assert "https://hud.test/jobs/" not in "".join(stderr)


def test_eval_stops_before_submitting_when_signed_out(
    hud: Hud, services: FakeServices, tasks: Path
) -> None:
    result = hud("eval", "tasks.py", "none", "--runtime", "hosted", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (1, "permission_denied"), result
    assert services.requests("api") == []


HOSTED_EVAL = ["eval", "tasks.py", "none", "--runtime", "hosted", "--dry-run"]


@pytest.mark.parametrize(
    ("files", "argv", "raised_at"),
    [
        ({"tasks.py": "tasks = []\nlimit = int('ten')\n"}, HOSTED_EVAL, "tasks.py, line 2"),
        (
            {"tasks.py": "from env import limits\n", "env.py": "\n\nlimits = {}['max']\n"},
            HOSTED_EVAL,
            "env.py, line 3",
        ),
        (
            {"pkg/fac.py": "def make_env():\n    return {}['max']\n"},
            ["serve", "pkg.fac:make_env"],
            "fac.py, line 2",
        ),
    ],
    ids=["in-the-tasks-file", "in-a-module-it-imports", "in-an-environment-factory"],
)
def test_an_error_in_your_file_names_the_file_and_line_that_raised_it(
    hud: Hud, files: dict[str, str], argv: list[str], raised_at: str
) -> None:
    write_files(hud.cwd, files)

    result = hud(*argv)

    assert result.exit_code == 1, result
    assert raised_at in result.stderr
