from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from hud import HudTask, Taskset
from hud.capabilities import Command, File, MCPCall
from hud.types import AgentConfig, ComposeProject, RuntimeConfig, Solution

from .conftest import TEAM_ID, USER_ID

if TYPE_CHECKING:
    from tests.conftest import Hud
    from tests.fixtures.services import FakeServices

TASKSET_ID = "eeeeeeee-0000-4000-8000-000000000001"
OTHER_ID = "eeeeeeee-0000-4000-8000-000000000002"
PROJECT_ID = "aaaaaaaa-0000-4000-8000-000000000002"
TASKS_PY = """\
from hud import Environment

env = Environment("example")


@env.template(id="solve")
async def solve(n: int = 0):
    yield f"solve {n}"
    yield 1.0


tasks = [solve(n=1), solve(n=2)]
"""
ONE, TWO = (HudTask(env="example", id="solve", args={"n": n}).slug for n in (1, 2))


def exported(*ns: int, env: str = "example") -> list[dict[str, Any]]:
    return [
        {
            "name": HudTask(env="example", id="solve", args={"n": n}).slug,
            "env": env,
            "scenario": "solve",
            "args": {"n": n},
        }
        for n in ns
    ]


@pytest.fixture
def platform(signed_in: FakeServices, hud: Hud) -> FakeServices:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    signed_in.route("api", "GET", "/v2/tasksets", json={"items": [], "total": 0})
    signed_in.route(
        "api",
        "POST",
        "/v2/tasks/upload",
        json={"taskset_id": TASKSET_ID, "tasks_created": 2, "tasks_updated": 0},
    )
    return signed_in


def holding(
    services: FakeServices, taskset_id: str, name: str, tasks: list[dict[str, Any]]
) -> None:
    services.route(
        "api",
        "GET",
        "/v2/tasksets",
        json={"items": [{"id": taskset_id, "name": name}], "total": 1},
    )
    services.route(
        "api", "GET", f"/v2/tasksets/{taskset_id}", json={"id": taskset_id, "name": name}
    )
    services.route(
        "api", "GET", f"/v2/tasksets/{taskset_id}/export", json={"name": name, "tasks": tasks}
    )


def linked(hud: Hud) -> dict[str, Any]:
    path = hud.cwd / ".hud" / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def link(hud: Hud, platform: FakeServices, **ids: str) -> None:
    origin = platform.url("api").removesuffix("/api")
    scope = {"origin": origin, "user_id": USER_ID, "team_id": TEAM_ID}
    (hud.cwd / ".hud").mkdir(exist_ok=True)
    (hud.cwd / ".hud" / "config.json").write_text(json.dumps({"scope": scope, **ids}))


def uploads(services: FakeServices) -> list[dict[str, Any]]:
    return services.bodies("api", "POST", "/v2/tasks/upload")


def test_the_first_sync_creates_the_taskset_with_every_task_and_links_it(
    platform: FakeServices, hud: Hud
) -> None:
    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert result.exit_code == 0, result
    (upload,) = uploads(platform)
    assert (upload["taskset_name"], "taskset_id" in upload) == ("demo", False)
    assert [(t["name"], t["env"], t["task_id"], t["args"]) for t in upload["tasks"]] == [
        (ONE, {"name": "example"}, "solve", {"n": 1}),
        (TWO, {"name": "example"}, "solve", {"n": 2}),
    ]
    assert linked(hud)["taskset_id"] == TASKSET_ID


@pytest.mark.parametrize(
    ("remote", "uploaded", "status"),
    [((1, 2), [], "up_to_date"), ((1,), [TWO], "synced")],
    ids=["an-unchanged-taskset-uploads-nothing", "a-new-task-uploads-only-itself"],
)
def test_a_sync_uploads_only_what_the_remote_taskset_lacks(
    remote: tuple[int, ...], uploaded: list[str], status: str, platform: FakeServices, hud: Hud
) -> None:
    holding(platform, TASKSET_ID, "demo", exported(*remote))

    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert (result.exit_code, result.json["status"]) == (0, status), result
    assert [[t["name"] for t in u["tasks"]] for u in uploads(platform)] == (
        [uploaded] if uploaded else []
    )
    assert all(u["taskset_id"] == TASKSET_ID for u in uploads(platform))


def test_a_task_whose_argument_changes_type_uploads_again(platform: FakeServices, hud: Hud) -> None:
    remote = exported(1, 2)
    remote[0]["args"] = {"n": True}
    holding(platform, TASKSET_ID, "demo", remote)

    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert (result.exit_code, result.json["status"]) == (0, "synced"), result
    assert [[t["name"] for t in u["tasks"]] for u in uploads(platform)] == [[ONE]]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"agent_config": {"system_prompt": {"text": "You are a grader.", "replace": True}}},
            id="replaces-the-system-prompt",
        ),
        pytest.param(
            {"solution": {"actions": [{"protocol": "mqtt", "topic": "door"}]}},
            id="acts-through-a-custom-capability",
        ),
    ],
)
def test_a_task_the_platform_cannot_take_is_refused_before_anything_uploads(
    fields: dict[str, Any], platform: FakeServices, hud: Hud
) -> None:
    row = {"env": "example", "id": "solve", "slug": "strict"}
    (hud.cwd / "rows.json").write_text(json.dumps([{**row, **fields}]))

    result = hud("sync", "tasks", "demo", "rows.json", "--yes", "--json")

    assert result.exit_code == 2, result
    assert "'strict'" in result.stderr + result.stdout
    assert uploads(platform) == []


def test_a_task_moved_to_another_env_uploads_again(platform: FakeServices, hud: Hud) -> None:
    holding(platform, TASKSET_ID, "demo", exported(1, 2, env="other"))

    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert (result.exit_code, result.json["status"]) == (0, "synced"), result
    assert [[(t["name"], t["env"]) for t in u["tasks"]] for u in uploads(platform)] == [
        [(ONE, {"name": "example"}), (TWO, {"name": "example"})]
    ]


def test_syncing_tasks_without_a_taskset_uses_the_linked_one_by_its_remote_name(
    platform: FakeServices, hud: Hud
) -> None:
    holding(platform, TASKSET_ID, "renamed", exported(1, 2))
    link(hud, platform, taskset_id=TASKSET_ID)

    result = hud("sync", "tasks", "--json")

    assert (result.exit_code, result.json["status"], result.json["taskset"]) == (
        0,
        "up_to_date",
        "renamed",
    ), result


@pytest.mark.parametrize(
    ("options", "relinked"), [([], False), (["--link"], True)], ids=["kept", "relinked"]
)
def test_syncing_another_taskset_moves_the_link_only_when_asked(
    options: list[str], *, relinked: bool, platform: FakeServices, hud: Hud
) -> None:
    holding(platform, OTHER_ID, "other", [])
    platform.route(
        "api",
        "POST",
        "/v2/tasks/upload",
        json={"taskset_id": OTHER_ID, "tasks_created": 2, "tasks_updated": 0},
    )
    link(hud, platform, taskset_id=TASKSET_ID)

    result = hud("sync", "tasks", "other", "tasks.py", *options, "--yes", "--json")

    assert result.exit_code == 0, result
    assert linked(hud)["taskset_id"] == (OTHER_ID if relinked else TASKSET_ID)


def test_a_taskset_name_matching_two_tasksets_is_a_usage_error_that_uploads_nothing(
    platform: FakeServices, hud: Hud
) -> None:
    matches = [{"id": TASKSET_ID, "name": "demo"}, {"id": OTHER_ID, "name": "demo"}]
    platform.route("api", "GET", "/v2/tasksets", json={"items": matches, "total": 2})

    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert (result.exit_code, result.json["error"], uploads(platform)) == (2, "usage", []), result
    assert TASKSET_ID in result.json["message"]


@pytest.mark.parametrize("given", [[], [TASKSET_ID]], ids=["linked", "named-by-id"])
def test_a_taskset_id_that_was_deleted_is_not_found(
    given: list[str], platform: FakeServices, hud: Hud
) -> None:
    link(hud, platform, taskset_id=TASKSET_ID)
    platform.route("api", "GET", f"/v2/tasksets/{TASKSET_ID}", status=404, json={"detail": "No"})

    result = hud("sync", "tasks", *given, "--force", "--yes", "--json")

    assert (result.exit_code, result.json["error"], uploads(platform)) == (1, "not_found", [])


def test_an_upload_the_platform_rejects_fails_the_sync_and_links_nothing(
    platform: FakeServices, hud: Hud
) -> None:
    detail = "Taskset belongs to another project"
    platform.route("api", "POST", "/v2/tasks/upload", status=400, json={"detail": detail})

    result = hud("sync", "tasks", "demo", "tasks.py", "--yes", "--json")

    assert result.exit_code == 1, result
    assert (detail in result.json["message"], linked(hud)) == (True, {})


@pytest.mark.parametrize(
    ("ref", "target"),
    [("demo", "tasks.json"), (TASKSET_ID, "out/tasks.jsonl")],
    ids=["by-name-to-json", "by-id-to-jsonl"],
)
def test_an_exported_taskset_loads_as_the_tasks_the_platform_holds(
    ref: str, target: str, platform: FakeServices, hud: Hud
) -> None:
    solve = {"path": "solve.sh", "content": "echo hi", "encoding": "utf-8", "executable": True}
    stored_by_an_earlier_release = {
        "kind": "solution",
        "steps": [
            {"kind": "ssh", "files": [solve], "command": "/solution/solve.sh", "env": {}},
            {"kind": "mcp", "tool": "add", "arguments": {"amount": 2}},
        ],
        "answer": None,
        "setup_args": {"stage_solution": True},
    }
    remote = [
        {
            "name": "one",
            "env": "lab",
            "scenario": "solve",
            "args": {"n": {"x": 2}},
            "columns": {"hard": True},
            "agent_config": {
                "system_prompt": "Be brief.",
                "timeout_seconds": 45,
                "max_steps": 5,
            },
        },
        {
            "name": "two",
            "env": "lab",
            "scenario": "solve",
            "validation": [stored_by_an_earlier_release],
            "runtime_config": {
                "compose": {
                    "document": {"services": {"main": {"image": "lab"}}},
                    "root": {"compose_path": "app/compose.yaml"},
                    "service_access": None,
                }
            },
        },
    ]
    holding(platform, TASKSET_ID, "demo", remote)

    result = hud("sync", "tasks", ref, "--export", target, "--json")

    assert result.exit_code == 0, result
    settings = {"system_prompt": "Be brief.", "max_steps": 5}
    solution = Solution(
        actions=[
            Command(
                files=[File(path="/solution/solve.sh", content=b"echo hi", executable=True)],
                command="/solution/solve.sh",
            ),
            MCPCall(name="add", arguments={"amount": 2}),
        ],
    )
    rows = [
        HudTask(
            env="lab",
            id="solve",
            slug="one",
            args={"n": {"x": 2}},
            metadata={"hard": True},
            timeout=45,
            agent_config=AgentConfig.model_validate(settings),
        ),
        HudTask(
            env="lab",
            id="solve",
            slug="two",
            solution=solution,
            runtime_config=RuntimeConfig(
                compose=ComposeProject(
                    root=hud.cwd.resolve(), file="app/compose.yaml", service_access=False
                )
            ),
        ),
    ]
    loaded = Taskset.from_file(hud.cwd / target, HudTask)
    assert [row.model_dump(mode="json", exclude_none=True) for row in loaded] == [
        row.model_dump(mode="json", exclude_none=True) for row in rows
    ]


@pytest.mark.parametrize("root", [{"compose_path": "compose.yaml"}, None], ids=["placed", "lost"])
def test_a_row_that_copied_its_compose_file_is_replaced_by_one_that_names_it(
    root: dict[str, str] | None, platform: FakeServices, hud: Hud
) -> None:
    copied = {"document": {"services": {"main": {"image": "lab"}}}, "root": root}
    row = {"name": "one", "env": "lab", "scenario": "solve"}
    holding(platform, TASKSET_ID, "demo", [{**row, "runtime_config": {"compose": copied}}])
    config = RuntimeConfig(compose=ComposeProject(root=hud.cwd))
    Taskset("demo", [HudTask(env="lab", id="solve", slug="one", runtime_config=config)]).to_file(
        hud.cwd / "tasks.json"
    )

    result = hud("sync", "tasks", "demo", "tasks.json", "--yes", "--json")

    assert result.exit_code == 0, result
    (upload,) = platform.bodies("api", "POST", "/v2/tasks/upload")
    (sent,) = upload["tasks"]
    assert sent["runtime_config"]["compose"] == {"file": "compose.yaml", "service_access": False}


@pytest.mark.parametrize("ref", ["demo", TASKSET_ID], ids=["by-name", "by-id"])
def test_exporting_a_taskset_the_platform_does_not_hold_names_it_and_writes_nothing(
    ref: str, platform: FakeServices, hud: Hud
) -> None:
    export = f"/v2/tasksets/{TASKSET_ID}/export"
    platform.route("api", "GET", export, status=404, json={"detail": "No"})

    result = hud("sync", "tasks", ref, "--export", "tasks.json", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert ref in result.json["message"]
    assert not (hud.cwd / "tasks.json").exists()
