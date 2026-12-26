from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pytest

from tests.conftest import Hud, write_files
from tests.fixtures import clis
from tests.fixtures.models import Turn

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import HudEnv
    from tests.fixtures.models import Models
    from tests.fixtures.services import FakeServices

API_KEY = "sk-hud-test"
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
def hud_eval(tmp_path: Path) -> Hud:
    return Hud(tmp_path / "work", module="hud.eval")


@pytest.fixture
def pi(hud_eval: Hud, hud_env: HudEnv, services: FakeServices) -> clis.Stub:
    root = hud_eval.cwd / "ws"
    stub = clis.Stub(root / ".stub", "pi", stdout=clis.answer("pi", "ok"))
    stub.install()
    hud_env.set(
        HUD_API_KEY=API_KEY,
        TEST_WORKSPACE=json.dumps({"root": str(root), "env": stub.shell_env()}),
    )
    return stub


@pytest.fixture
def tasks(hud_eval: Hud, pi: clis.Stub) -> Path:
    path = hud_eval.cwd / "tasks.py"
    path.write_text(tasks_source())
    return path


def run(hud_eval: Hud, *argv: str) -> Any:
    result = hud_eval(*argv, "--json")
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
    hud_eval: Hud,
    pi: clis.Stub,
    grade: str,
    selection: list[str],
    exit_code: int,
    rewards: list[float | None],
    errors: list[bool],
) -> None:
    (hud_eval.cwd / "tasks.py").write_text(tasks_source(f"1.0 if n == 0 else {grade}"))

    result = hud_eval("tasks.py", "pi", *selection, "--json")

    assert result.exit_code == exit_code, result
    runs = sorted(result.json["runs"], key=lambda run: run["is_error"])
    assert [run["reward"] for run in runs] == rewards
    assert [run["is_error"] for run in runs] == errors
    assert result.json["error_count"] == sum(errors)


def test_eval_grades_a_run_whose_model_failed_and_reports_the_failure(
    hud_eval: Hud, pi: clis.Stub, tasks: Path
) -> None:
    pi.stdout = clis.jsonl(
        clis.PI_STARTED,
        clis.pi_assistant(stop="error", error="400: model unavailable"),
        clis.PI_SETTLED,
    )
    pi.install()

    document = run(hud_eval, "tasks.py", "pi")

    (failed,) = document["runs"]
    assert (failed["reward"], failed["is_error"], document["error_count"]) == (0.0, False, 0)
    assert "model unavailable" in failed["trace_error"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param(["tasks.py", "pi"], ["solve 0"], id="the-first-by-default"),
        pytest.param(["tasks.py", "pi", "--task-ids", "1"], ["solve 1"], id="by-index"),
        pytest.param(
            ["pi", "--all"], ["solve 0", "solve 1"], id="the-current-directory-with-no-source"
        ),
    ],
)
def test_eval_runs_the_tasks_it_selects(
    hud_eval: Hud, pi: clis.Stub, tasks: Path, argv: list[str], expected: list[str]
) -> None:
    run(hud_eval, *argv)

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
            ["z-ai/glm-5.2", "-m", "glm-5.2"],
            {},
            {"model": "z-ai/glm-5.2"},
            id="one-model-by-two-of-its-names",
        ),
        pytest.param(
            ["glm-5.2"],
            {"OPENAI_API_KEY": "custom-key", "OPENAI_BASE_URL": "URL"},
            {"key": "custom-key", "host": "localhost", "model": "z-ai/glm-5.2"},
            id="a-model-name-with-your-own-key",
        ),
        pytest.param(
            ["openai_compatible", "-m", "123"],
            {"OPENAI_API_KEY": "custom-key", "OPENAI_BASE_URL": "URL"},
            {"key": "custom-key", "host": "localhost", "model": "123"},
            id="custom-endpoint-with-a-numeric-model-name",
        ),
        pytest.param(
            ["pi", "-c", 'pi.completion_kwargs={"temperature": 0.5}', "-c", "claude.model=other"],
            {},
            {"temperature": 0.5},
            id="one-agents-json-value",
        ),
        pytest.param(
            ["pi", "-m", "123", "-c", "claude.env.TOKEN=x"],
            {},
            {"model": "123"},
            id="another-agents-dotted-setting",
        ),
    ],
)
def test_the_agent_reaches_its_model_with_the_right_key_and_settings(
    hud_eval: Hud,
    pi: clis.Stub,
    services: FakeServices,
    models: Models,
    hud_env: HudEnv,
    tasks: Path,
    argv: list[str],
    env: dict[str, str],
    expected: dict[str, Any],
) -> None:
    services.route("api", "GET", "/v2/models", json={"items": [GLM], "total": 1})
    models.script([Turn(text="ok")])
    replace(pi, sends_model_request=True).install()
    custom = models.url.replace("127.0.0.1", "localhost")
    hud_env.set(**{name: value.replace("URL", custom) for name, value in env.items()})

    run(hud_eval, "tasks.py", *argv)

    (request,) = models.requests()
    observed = {
        "model": request.model,
        "key": request.credential,
        "host": urlsplit(f"http://{request.headers['host']}").hostname,
        "temperature": request.body.get("temperature"),
    }
    assert {name: observed[name] for name in expected} == expected


@pytest.mark.parametrize("second", ["my-model", "gpt-5.4"], ids=["unlisted", "listed"])
def test_a_model_beside_another_is_refused_by_both_names(
    hud_eval: Hud, services: FakeServices, tasks: Path, second: str
) -> None:
    listed = [GLM, {**GLM, "id": "gpt-5.4", "model_name": "gpt-5.4"}]
    services.route("api", "GET", "/v2/models", json={"items": listed, "total": 2})

    result = hud_eval("tasks.py", "glm-5.2", "-m", second)

    assert (result.exit_code, result.stdout) == (2, ""), result
    assert "z-ai/glm-5.2" in result.stderr
    assert second in result.stderr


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
    hud_eval: Hud,
    pi: clis.Stub,
    tmp_path: Path,
    files: dict[str, str],
    source: str,
    outcome: tuple[int, float | None, int],
) -> None:
    project = tmp_path / "project"
    write_files(project, files)

    result = hud_eval(str(project / source), "pi", "--all", "--json")

    assert result.exit_code == (outcome[2] > 0), result
    document = result.json
    assert (document["run_count"], document["mean_reward"], document["error_count"]) == outcome


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_terminating_eval_tears_down_the_environments_it_spawned(
    hud_eval: Hud, pi: clis.Stub
) -> None:
    pi.hang = True
    pi.install()
    pids = hud_eval.cwd / "env.pids"
    (hud_eval.cwd / "tasks.py").write_text(
        f"import os\n{tasks_source()}\n\n@env.initialize\nasync def record_pid() -> None:\n"
        f"    with open({str(pids)!r}, 'a') as out:\n"
        "        out.write(f'{os.getpid()}\\n')\n"
    )
    process = hud_eval.start("tasks.py", "pi", "--group", "2")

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


def test_eval_stops_an_agent_at_the_timeout_it_is_given_and_grades_the_task(
    hud_eval: Hud, pi: clis.Stub, tasks: Path
) -> None:
    pi.hang = True
    pi.install()

    document = run(hud_eval, "tasks.py", "pi", "--agent-timeout", "1")

    (ran,) = document["runs"]
    assert (ran["is_error"], ran["trace_error"]) == (False, "agent timed out after 1s")


NO_ANSWER = (
    'from hud import Environment\nenv = Environment("demo")\n'
    '@env.template(id="solve")\nasync def solve():\n'
    '    answer = yield "solve"\n'
    "    yield 1.0 if answer is None else 0.0\n"
    "tasks = [solve()]\n"
)


def test_the_none_agent_runs_signed_out_and_its_task_is_graded_on_no_answer(
    hud_eval: Hud, hud_env: HudEnv
) -> None:
    write_files(hud_eval.cwd, {"tasks.py": NO_ANSWER})

    document = run(hud_eval, "tasks.py", "none")

    assert (document["run_count"], document["mean_reward"], document["error_count"]) == (1, 1.0, 0)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["tasks.py", "gemini"], id="gemini"),
        pytest.param(["tasks.py", "pi", "-m", "a", "-c", "model=b"], id="two-models"),
        pytest.param(["tasks.py", "pi", "--runtime", "hosted"], id="no-such-runtime"),
        pytest.param(["tasks.py", "pi", "--task-ids", "0,7"], id="a-task-that-does-not-exist"),
        pytest.param(["tasks.py", "pi", "--group", "0"], id="no-runs-per-task"),
        pytest.param(["cut-short.json", "pi"], id="an-unreadable-data-file"),
        pytest.param(["My Tasks", "pi"], id="a-platform-taskset"),
    ],
)
def test_arguments_that_name_no_run_are_refused_before_an_agent_starts(
    hud_eval: Hud, pi: clis.Stub, tasks: Path, argv: list[str]
) -> None:
    write_files(hud_eval.cwd, {"cut-short.json": '[{"env": "demo"'})

    result = hud_eval(*argv)

    assert (result.exit_code, result.stdout) == (2, ""), result
    assert pi.captures() == []


@pytest.mark.parametrize("line", ["limit = int('ten')", "import missing_dependency"])
def test_an_error_in_your_tasks_file_shows_the_line_that_raised_it(
    hud_eval: Hud, line: str
) -> None:
    write_files(hud_eval.cwd, {"tasks.py": f"{line}\ntasks = []\n"})

    result = hud_eval("tasks.py", "none")

    assert (result.exit_code, result.stdout) == (1, ""), result
    assert "tasks.py, line 1: " in result.stderr
    assert "Traceback" not in result.stderr


def test_eval_runs_a_directory_without_a_file_that_cannot_import_and_names_it(
    hud_eval: Hud,
) -> None:
    write_files(hud_eval.cwd, {"tasks.py": NO_ANSWER, "train.py": "import missing_dependency\n"})

    result = hud_eval("none", "--json")

    assert (result.exit_code, result.json["run_count"]) == (0, 1), result
    assert "train.py" in result.stderr
    assert "missing_dependency" in result.stderr


@pytest.mark.parametrize(
    ("module", "argv", "code"),
    [
        pytest.param("hud.eval", ["none"], 2, id="tasks"),
        pytest.param("hud.environment", ["."], 1, id="an-environment"),
    ],
)
def test_a_directory_with_nothing_to_load_fails_with_the_import_error_behind_it(
    tmp_path: Path, module: str, argv: list[str], code: int
) -> None:
    write_files(tmp_path / "work", {"tasks.py": f"import missing_dependency\n{NO_ANSWER}"})

    result = Hud(tmp_path / "work", module=module)(*argv)

    assert (result.exit_code, result.stdout) == (code, ""), result
    assert "missing_dependency" in result.stderr.splitlines()[-1]


@pytest.mark.parametrize("argv", [["--runtime", "hud"], ["--gateway"]])
def test_a_key_in_a_dotfile_does_not_sign_a_local_run_in(
    hud_eval: Hud, hud_env: HudEnv, services: FakeServices, argv: list[str]
) -> None:
    write_files(hud_env.home / ".hud", {".env": "HUD_API_KEY=from-hud-set\n"})
    write_files(hud_eval.cwd, {".env": "HUD_API_KEY=from-project\n", "tasks.py": NO_ANSWER})

    result = hud_eval("tasks.py", "none", *argv)

    assert (result.exit_code, result.stdout, services.requests()) == (1, "", []), result
