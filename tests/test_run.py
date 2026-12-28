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
def local(tmp_path: Path) -> Hud:
    return Hud(tmp_path / "work", module="hud.run")


@pytest.fixture
def pi(local: Hud, hud_env: HudEnv, services: FakeServices) -> clis.Stub:
    root = local.cwd / "ws"
    stub = clis.Stub(root / ".stub", "pi", stdout=clis.answer("pi", "ok"))
    stub.install()
    hud_env.set(
        HUD_API_KEY=API_KEY,
        TEST_WORKSPACE=json.dumps({"root": str(root), "env": stub.shell_env()}),
    )
    return stub


@pytest.fixture
def tasks(local: Hud, pi: clis.Stub) -> Path:
    path = local.cwd / "tasks.py"
    path.write_text(tasks_source())
    return path


def run(local: Hud, *argv: str) -> Any:
    result = local(*argv, "--json")
    assert result.exit_code == 0, result
    return result.json


def prompts(stub: clis.Stub) -> list[str]:
    return sorted(clis.prompt("pi", capture["stdin"]) for capture in stub.captures())


@pytest.mark.parametrize(
    ("selection", "exit_code", "rewards"),
    [
        pytest.param(["--all"], 0, [0.0, None], id="one-run-graded"),
        pytest.param(["--task-ids", "1"], 1, [None], id="no-run-graded"),
    ],
)
def test_run_fails_when_no_run_is_graded(
    local: Hud, pi: clis.Stub, selection: list[str], exit_code: int, rewards: list[float | None]
) -> None:
    (local.cwd / "tasks.py").write_text(tasks_source("0.0 if n == 0 else 1 / 0"))

    result = local("tasks.py", "pi", *selection, "--json")

    assert result.exit_code == exit_code, result
    assert [run["reward"] for run in result.json["runs"]] == rewards
    assert [run["is_error"] for run in result.json["runs"]] == [r is None for r in rewards]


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
def test_only_the_selected_tasks_run(
    local: Hud, pi: clis.Stub, tasks: Path, argv: list[str], expected: list[str]
) -> None:
    run(local, *argv)

    assert prompts(pi) == expected


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        pytest.param(["pi"], {}, {"key": API_KEY, "host": "127.0.0.1"}, id="gateway-by-default"),
        pytest.param(
            ["pi", "--model", "z-ai/glm-5.2", "-c", 'completion_kwargs={"temperature": 0.5}'],
            {"OPENAI_API_KEY": "custom-key", "OPENAI_BASE_URL": "URL"},
            {
                "key": "custom-key",
                "host": "localhost",
                "model": "z-ai/glm-5.2",
                "temperature": 0.5,
            },
            id="a-model-with-your-own-key-and-a-json-value",
        ),
    ],
)
def test_the_agent_reaches_its_model_with_the_right_key_and_settings(
    local: Hud,
    pi: clis.Stub,
    models: Models,
    hud_env: HudEnv,
    tasks: Path,
    argv: list[str],
    env: dict[str, str],
    expected: dict[str, Any],
) -> None:
    models.script([Turn(text="ok")])
    replace(pi, sends_model_request=True).install()
    custom = models.url.replace("127.0.0.1", "localhost")
    hud_env.set(**{name: value.replace("URL", custom) for name, value in env.items()})

    run(local, "tasks.py", *argv)

    (request,) = models.requests()
    observed = {
        "model": request.model,
        "key": request.credential,
        "host": urlsplit(f"http://{request.headers['host']}").hostname,
        "temperature": request.body.get("temperature"),
    }
    assert {name: observed[name] for name in expected} == expected


def named(name: str, reward: str) -> str:
    return (
        f"from hud import Environment\nenv = Environment({name!r})\n"
        + workspace()
        + '@env.template(id="solve")\nasync def solve():\n'
        f'    answer = yield "answer ok"\n    yield {reward}\n'
    )


LAYOUTS: dict[str, tuple[dict[str, str], str, tuple[int, float | None, int]]] = {
    "a row picks its env by name among several": (
        {
            "bound_env.py": named("bound", 'float(answer == "ok")'),
            "other_env.py": named("unrelated", "0.0"),
            "env.py": "from bound_env import env as bound\nfrom other_env import env as other\n",
            "rows.json": '{"env": "bound", "id": "solve"}\n',
        },
        "rows.json",
        (1, 1.0, 0),
    ),
    "two envs sharing the row's name error the row": (
        {
            "bound_env.py": named("bound", 'float(answer == "ok")'),
            "other_env.py": named("bound", "0.0"),
            "env.py": "from bound_env import env as bound\nfrom other_env import env as other\n",
            "rows.json": '{"env": "bound", "id": "solve"}\n',
        },
        "rows.json",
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
def test_a_projects_rows_run_in_the_environments_they_name(
    local: Hud,
    pi: clis.Stub,
    tmp_path: Path,
    files: dict[str, str],
    source: str,
    outcome: tuple[int, float | None, int],
) -> None:
    project = tmp_path / "project"
    write_files(project, files)

    result = local(str(project / source), "pi", "--all", "--json")

    assert result.exit_code == (outcome[2] > 0), result
    document = result.json
    assert (document["run_count"], document["mean_reward"], document["error_count"]) == outcome


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_terminating_a_run_tears_down_the_environments_it_spawned(
    local: Hud, pi: clis.Stub
) -> None:
    pi.hang = True
    pi.install()
    pids = local.cwd / "env.pids"
    (local.cwd / "tasks.py").write_text(
        f"import os\n{tasks_source()}\n\n@env.initialize\nasync def record_pid() -> None:\n"
        f"    with open({str(pids)!r}, 'a') as out:\n"
        "        out.write(f'{os.getpid()}\\n')\n"
    )
    process = local.start("tasks.py", "pi", "--group", "2")

    try:
        deadline = time.monotonic() + 60
        while len(pi.captures()) < 2:
            assert process.poll() is None, process.communicate()
            assert time.monotonic() < deadline, "the run never started pi"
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


def test_an_agent_that_times_out_is_still_graded(local: Hud, pi: clis.Stub, tasks: Path) -> None:
    pi.hang = True
    pi.install()

    document = run(local, "tasks.py", "pi", "--agent-timeout", "1")

    (ran,) = document["runs"]
    assert (ran["is_error"], ran["trace_error"]) == (False, "agent timed out after 1s")


NO_ANSWER = (
    'from hud import Environment\nenv = Environment("demo")\n'
    '@env.template(id="solve")\nasync def solve():\n'
    '    answer = yield "solve"\n'
    "    yield 1.0 if answer is None else 0.0\n"
    "tasks = [solve()]\n"
)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["tasks.py", "pi", "--runtime", "hosted"], id="no-such-runtime"),
        pytest.param(["tasks.py", "pi", "--task-ids", "0,7"], id="a-task-that-does-not-exist"),
        pytest.param(["My Tasks", "pi"], id="a-platform-taskset"),
        pytest.param(["."], id="a-directory-and-no-agent"),
        pytest.param(["tasks.py", "glm-5.2"], id="a-model-in-place-of-the-agent"),
    ],
)
def test_bad_arguments_start_no_agent(
    local: Hud, pi: clis.Stub, tasks: Path, argv: list[str]
) -> None:
    result = local(*argv)

    assert (result.exit_code, result.stdout) == (2, ""), result
    assert pi.captures() == []


def test_the_none_agent_runs_signed_out_and_a_file_that_cannot_import_is_named(
    local: Hud,
) -> None:
    write_files(local.cwd, {"tasks.py": NO_ANSWER, "train.py": "import missing_dependency\n"})

    result = local("none", "--json")

    assert (result.exit_code, result.json["mean_reward"]) == (0, 1.0), result
    assert "train.py" in result.stderr
    assert "missing_dependency" in result.stderr


def test_a_key_in_a_dotfile_does_not_sign_a_local_run_in(
    local: Hud, hud_env: HudEnv, services: FakeServices
) -> None:
    write_files(hud_env.home / ".hud", {".env": "HUD_API_KEY=from-hud-set\n"})
    write_files(local.cwd, {".env": "HUD_API_KEY=from-project\n", "tasks.py": NO_ANSWER})

    result = local("tasks.py", "none", "--runtime", "hud")

    assert (result.exit_code, result.stdout, services.requests()) == (1, "", []), result
