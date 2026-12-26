from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import replace
from threading import Event, Thread
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import UUID

import pytest

from tests.conftest import write_files
from tests.fixtures import clis
from tests.fixtures.models import Turn

from .conftest import API_KEY

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud, HudEnv
    from tests.fixtures.models import Models
    from tests.fixtures.services import FakeServices

WORKSPACE = """
import json as _json, os as _os
_workspace = _json.loads(_os.environ["TEST_WORKSPACE"])
{env}.workspace(_workspace["root"], guest_path=_workspace["root"], env=_workspace["env"])
"""


def workspace(env: str = "env") -> str:
    return WORKSPACE.format(env=env)


def tasks_source(grade: str = '1.0 if answer == "ok" else 0.0') -> str:
    return (
        'from hud import Environment\nenv = Environment("demo")\n'
        + workspace()
        + '@env.template(id="solve")\nasync def solve(n: int = 0):\n'
        + '    answer = yield f"solve {n}"\n'
        + f"    yield {grade}\n"
        + "tasks = [solve(n=0), solve(n=1)]\n"
    )


@pytest.fixture
def pi(hud: Hud, hud_env: HudEnv, signed_in: FakeServices) -> clis.Stub:
    root = hud.cwd / "ws"
    stub = clis.Stub(root / ".stub", "pi", stdout=clis.answer("pi", "ok"))
    stub.install()
    hud_env.set(TEST_WORKSPACE=json.dumps({"root": str(root), "env": stub.shell_env()}))
    return stub


@pytest.fixture
def tasks(hud: Hud, pi: clis.Stub) -> Path:
    path = hud.cwd / "tasks.py"
    path.write_text(tasks_source())
    return path


def run(hud: Hud, *argv: str) -> Any:
    result = hud("eval", *argv, "--yes", "--json")
    assert result.exit_code == 0, result
    return result.json


def prompts(stub: clis.Stub) -> list[str]:
    return sorted(clis.prompt("pi", capture["stdin"]) for capture in stub.captures())


@pytest.mark.parametrize(
    ("grade", "selection", "exit_code", "rewards", "errors"),
    [
        pytest.param(
            "0.0", ["--all"], 0, [1.0, 0.0], [False, False], id="a-low-reward-is-not-an-error"
        ),
        pytest.param(
            '{"score": 0.0, "isError": True, "content": "grader unavailable"}',
            ["--all"],
            0,
            [1.0, None],
            [False, True],
            id="a-grade-error",
        ),
        pytest.param("1 / 0", ["--all"], 0, [1.0, None], [False, True], id="a-grader-crash"),
        pytest.param("1 / 0", ["--task-ids", "1"], 1, [None], [True], id="no-run-graded"),
    ],
)
def test_eval_reports_every_run_and_fails_when_none_was_graded(
    hud: Hud,
    pi: clis.Stub,
    grade: str,
    selection: list[str],
    exit_code: int,
    rewards: list[float | None],
    errors: list[bool],
) -> None:
    (hud.cwd / "tasks.py").write_text(tasks_source(f"1.0 if n == 0 else {grade}"))

    result = hud("eval", "tasks.py", "pi", *selection, "--yes", "--json")

    assert result.exit_code == exit_code, result
    runs = sorted(result.json["runs"], key=lambda run: run["is_error"])
    assert [run["reward"] for run in runs] == rewards
    assert [run["is_error"] for run in runs] == errors
    assert result.json["error_count"] == sum(errors)


def test_eval_grades_a_run_whose_model_failed_and_reports_the_failure(
    hud: Hud, pi: clis.Stub, tasks: Path
) -> None:
    pi.stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant(stop="error", error="400: model unavailable"),
        clis.PI_SETTLED,
    )
    pi.install()

    document = run(hud, "tasks.py", "pi")

    (failed,) = document["runs"]
    assert (failed["reward"], failed["is_error"], document["error_count"]) == (0.0, False, 0)
    assert "model unavailable" in failed["trace_error"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param([], ["solve 0"], id="the-first-by-default"),
        pytest.param(["--task-ids", "1"], ["solve 1"], id="by-index"),
    ],
)
def test_eval_runs_the_tasks_it_selects(
    hud: Hud, pi: clis.Stub, tasks: Path, argv: list[str], expected: list[str]
) -> None:
    run(hud, "tasks.py", "pi", *argv)

    assert prompts(pi) == expected


GLM = {
    "id": "z-ai/glm-5.2",
    "model_name": "z-ai/glm-5.2",
    "sdk_agent_type": "openai_compatible",
    "provider": {"name": "openai"},
}


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        pytest.param(["pi"], {}, {"key": API_KEY, "host": "127.0.0.1"}, id="gateway-by-default"),
        pytest.param(
            ["pi", "-m", "z-ai/glm-5.2", "-c", "model=moonshotai/kimi-k2.6"],
            {},
            {"model": "z-ai/glm-5.2"},
            id="model-flag-wins-over-config",
        ),
        pytest.param(["glm-5.2"], {}, {"model": "z-ai/glm-5.2"}, id="catalog-alias"),
        pytest.param(
            ["openai_compatible", "-m", "custom"],
            {"OPENAI_API_KEY": "custom-key", "OPENAI_BASE_URL": "URL"},
            {"key": "custom-key", "host": "localhost", "model": "custom"},
            id="custom-endpoint",
        ),
        pytest.param(
            ["pi", "-c", 'completion_kwargs={"temperature": 0.5}'],
            {},
            {"temperature": 0.5},
            id="json-config-value",
        ),
    ],
)
def test_the_agent_reaches_its_model_with_the_right_key_and_settings(
    hud: Hud,
    pi: clis.Stub,
    signed_in: FakeServices,
    models: Models,
    hud_env: HudEnv,
    tasks: Path,
    argv: list[str],
    env: dict[str, str],
    expected: dict[str, Any],
) -> None:
    signed_in.route("api", "GET", "/v2/models", json={"items": [GLM], "total": 1})
    models.script([Turn(text="ok")])
    replace(pi, sends_model_request=True).install()
    custom = models.url.replace("127.0.0.1", "localhost")
    hud_env.set(**{name: value.replace("URL", custom) for name, value in env.items()})

    run(hud, "tasks.py", *argv)

    (request,) = models.requests()
    observed = {
        "model": request.model,
        "key": request.credential,
        "host": urlsplit(f"http://{request.headers['host']}").hostname,
        "temperature": request.body.get("temperature"),
    }
    assert {name: observed[name] for name in expected} == expected


ENV = 'from hud import Environment\nenv = Environment("local-test")\n' + workspace()
SOLVE = (
    '@env.template(id="solve")\nasync def solve():\n'
    '    answer = yield "answer ok"\n'
    '    yield 1.0 if answer == "ok" else 0.0\n'
)


def named(name: str, reward: str) -> str:
    return (
        f"from hud import Environment\nenv = Environment({name!r})\n"
        + workspace()
        + '@env.template(id="solve")\nasync def solve():\n'
        f'    answer = yield "answer ok"\n    yield {reward}\n'
    )


LAYOUTS: dict[str, tuple[dict[str, str], str, tuple[int, float | None, int]]] = {
    "tasks beside the env": (
        {"env.py": ENV + SOLVE, "tasks.py": "from env import solve\ntasks = [solve()]\n"},
        "tasks.py",
        (1, 1.0, 0),
    ),
    "a taskset of templates imported from the env": (
        {
            "env.py": ENV + SOLVE,
            "tasks.py": "from hud import Taskset\nfrom env import solve\n"
            'tasks = Taskset("t", [solve()])\n',
        },
        "tasks.py",
        (1, 1.0, 0),
    ),
    "json rows beside the env": (
        {"env.py": ENV + SOLVE, "tasks.json": json.dumps([{"env": "local-test", "id": "solve"}])},
        "tasks.json",
        (1, 1.0, 0),
    ),
    "a row picks its env by name among several": (
        {
            "bound_env.py": named("bound", 'float(answer == "ok")'),
            "env.py": named("unrelated", "0.0"),
            "rows.json": '{"env": "bound", "id": "solve"}\n',
        },
        "rows.json",
        (1, 1.0, 0),
    ),
    "two envs sharing the row's name error the row": (
        {
            "bound_env.py": named("bound", 'float(answer == "ok")'),
            "env.py": named("bound", "0.0"),
            "tasks.py": "from bound_env import solve\ntasks = [solve()]\n",
        },
        ".",
        (1, None, 1),
    ),
    "a verifier in another module of the project": (
        {
            "core.py": 'from hud import Environment\nactor = Environment("actor")\n'
            + workspace("actor"),
            "actor.py": "from core import actor\n"
            '@actor.template(id="solve")\nasync def solve():\n'
            '    answer = yield "answer ok"\n    yield {"score": 0.0, "answer": answer}\n',
            "judge.py": "from core import actor\n"
            '@actor.template(id="verify")\nasync def verify():\n'
            '    answer = yield ""\n    yield 1.0 if answer == "ok" else 0.0\n',
            "env.py": "from core import actor\nfrom actor import solve\nfrom judge import verify\n",
            "tasks.py": "from hud import HudTask\nfrom env import verify\n"
            'tasks = [HudTask(env="actor", id="solve", verifier=verify())]\n',
        },
        "tasks.py",
        (1, 1.0, 0),
    ),
}


@pytest.mark.parametrize(("files", "source", "outcome"), LAYOUTS.values(), ids=LAYOUTS.keys())
def test_eval_runs_a_projects_rows_in_the_environments_they_name(
    hud: Hud,
    pi: clis.Stub,
    tmp_path: Path,
    files: dict[str, str],
    source: str,
    outcome: tuple[int, float | None, int],
) -> None:
    project = tmp_path / "project"
    write_files(project, files)

    result = hud("eval", str(project / source), "pi", "--all", "--yes", "--json")

    assert result.exit_code == (outcome[2] > 0), result
    document = result.json
    assert (document["run_count"], document["mean_reward"], document["error_count"]) == outcome


@pytest.mark.parametrize(
    ("argv", "hosted"),
    [
        pytest.param(["My Tasks"], True, id="a-platform-taskset-runs-hosted"),
        pytest.param(["tasks.py"], False, id="a-tasks-file-runs-locally"),
        pytest.param(["tasks.py", "--runtime", "hosted"], True, id="the-flag-asks-for-hosted"),
    ],
)
def test_eval_runs_each_row_where_its_placement_says(
    hud: Hud,
    pi: clis.Stub,
    signed_in: FakeServices,
    tasks: Path,
    argv: list[str],
    *,
    hosted: bool,
) -> None:
    taskset_id = "eeeeeeee-0000-4000-8000-000000000001"
    signed_in.route(
        "api",
        "GET",
        "/v2/tasksets",
        json={"items": [{"id": taskset_id, "name": "My Tasks"}], "total": 1},
    )
    signed_in.route(
        "api",
        "GET",
        f"/v2/tasksets/{taskset_id}/export",
        json={"name": "My Tasks", "tasks": [{"name": "one", "env": "demo", "scenario": "solve"}]},
    )
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "completed", "reward": 0.5})
    document = run(hud, argv[0], "pi", *argv[1:])

    assert document["mean_reward"] == (0.5 if hosted else 1.0)
    assert len(signed_in.requests("api", "POST", "/v2/rollouts/submit")) == hosted
    assert prompts(pi) == ([] if hosted else ["solve 0"])


def test_interrupting_a_hosted_eval_cancels_every_rollout_on_the_platform(
    hud: Hud, signed_in: FakeServices, tasks: Path
) -> None:
    signed_in.route("api", "POST", "/v2/rollouts/submit", json={"status": "queued"})
    signed_in.route("api", "GET", "/v2/trace/{id}", json={"status": "running"})
    signed_in.route("api", "POST", "/v2/rollouts/cancel", json={"status": "accepted"})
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


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_terminating_eval_tears_down_the_environments_it_spawned(hud: Hud, pi: clis.Stub) -> None:
    pi.hang = True
    pi.install()
    pids = hud.cwd / "env.pids"
    (hud.cwd / "tasks.py").write_text(
        f"import os\n{tasks_source()}\n\n@env.initialize\nasync def record_pid() -> None:\n"
        f"    with open({str(pids)!r}, 'a') as out:\n"
        "        out.write(f'{os.getpid()}\\n')\n"
    )
    process = hud.start("eval", "tasks.py", "pi", "--group", "2", "--yes")

    try:
        deadline = time.monotonic() + 60
        while len(pi.captures()) < 2:
            assert process.poll() is None, process.communicate()
            assert time.monotonic() < deadline, "hud eval never started pi"
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=30)
    finally:
        process.kill()
        spawned = [int(pid) for pid in pids.read_text().split()] if pids.exists() else []
        running = [pid for pid in spawned if alive(pid)]
        for pid in running:
            os.kill(pid, signal.SIGKILL)

    assert len(spawned) == 2
    assert running == []
    assert process.returncode == 128 + signal.SIGTERM


@pytest.mark.parametrize(
    ("verbosity", "reporting"),
    [
        pytest.param([], True, id="default"),
        pytest.param(["-v"], True, id="verbose"),
        pytest.param(["-vv"], True, id="debug"),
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


def test_eval_stops_an_agent_at_the_timeout_it_is_given_and_grades_the_task(
    hud: Hud, pi: clis.Stub, tasks: Path
) -> None:
    pi.hang = True
    pi.install()

    document = run(hud, "tasks.py", "pi", "--agent-timeout", "1")

    (ran,) = document["runs"]
    assert (ran["is_error"], ran["trace_error"]) == (False, "agent timed out after 1s")


def test_the_none_agent_runs_signed_out_and_its_task_is_graded_on_no_answer(
    hud: Hud, hud_env: HudEnv
) -> None:
    (hud.cwd / "tasks.py").write_text(
        'from hud import Environment\nenv = Environment("demo")\n'
        '@env.template(id="solve")\nasync def solve():\n'
        '    answer = yield "solve"\n'
        "    yield 1.0 if answer is None else 0.0\n"
        "tasks = [solve()]\n"
    )

    document = run(hud, "tasks.py", "none")

    assert (document["run_count"], document["mean_reward"], document["error_count"]) == (1, 1.0, 0)


def test_the_gemini_agent_type_is_refused_until_it_has_an_agent(
    hud: Hud, pi: clis.Stub, tasks: Path
) -> None:
    result = hud("eval", "tasks.py", "gemini", "--yes", "--json")

    assert result.exit_code != 0, result
    assert "agent type 'gemini' has no agent" in result.json["message"], result
    assert pi.captures() == []


@pytest.mark.parametrize("argv", [["--runtime", "hud"], ["--runtime", "hosted"], ["--gateway"]])
def test_eval_that_needs_the_platform_stops_before_running_when_signed_out(
    hud: Hud, hud_env: HudEnv, argv: list[str]
) -> None:
    (hud.cwd / "tasks.py").write_text(tasks_source())

    result = hud("eval", "tasks.py", "none", *argv, "--yes", "--json")

    assert result.exit_code != 0, result
    assert result.json["error"] == "permission_denied", result


HOSTED_EVAL = ["eval", "tasks.py", "noop", "--runtime", "hosted", "--dry-run"]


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
