from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from tests.conftest import Hud
    from tests.fixtures.services import FakeServices, Request

SOURCE_ID = "eeeeeeee-0000-4000-8000-000000000001"
TARGET_ID = "eeeeeeee-0000-4000-8000-000000000002"
CREATED_ID = "eeeeeeee-0000-4000-8000-000000000003"
LOCKED_ID = "eeeeeeee-0000-4000-8000-000000000004"
PROJECT_ID = "cccccccc-0000-4000-8000-000000000001"
HELLO_ID = "11111111-0000-4000-8000-000000000001"
GREET_ID = "11111111-0000-4000-8000-000000000002"
HELLO_VERSION = "33333333-0000-4000-8000-000000000001"
GREET_VERSION = "33333333-0000-4000-8000-000000000002"
OLD_HELLO_VERSION = "33333333-0000-4000-8000-000000000003"
JOB_ID = "aaaaaaaa-0000-4000-8000-000000000001"
HELLO_TRACE = "22222222-0000-4000-8000-000000000001"
GREET_TRACE = "22222222-0000-4000-8000-000000000002"
OLD_TRACE = "22222222-0000-4000-8000-000000000003"


def page(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "total": len(items), "limit": 1000, "offset": 0}


def task(task_id: str, external_id: str, version: str, name: str | None = None) -> dict[str, Any]:
    return {
        "id": task_id,
        "name": name or external_id,
        "external_id": external_id,
        "latest_version_id": version,
    }


def copied(request: Request, refused: frozenset[str] = frozenset()) -> Reply:
    ids = request.json["task_ids"]
    return Reply(
        json={
            "copied": [
                {"source_task_id": tid, "task_id": tid} for tid in ids if tid not in refused
            ],
            "failures": [
                {"task_id": tid, "code": "slug_conflict", "reason": "The target has this slug"}
                for tid in ids
                if tid in refused
            ],
            "environments": [],
            "traces_copied": len(request.json.get("trace_ids") or []),
            "comments_copied": 0,
        }
    )


@pytest.fixture
def platform(signed_in: FakeServices) -> FakeServices:
    for taskset_id, name, can_edit in [
        (SOURCE_ID, "tb2", True),
        (TARGET_ID, "tb2-hard", True),
        (LOCKED_ID, "read-only", False),
    ]:
        signed_in.route(
            "api",
            "GET",
            f"/v2/tasksets/{taskset_id}",
            json={"id": taskset_id, "name": name, "can_edit": can_edit},
        )
    signed_in.route(
        "api",
        "GET",
        f"/v2/tasksets/{SOURCE_ID}/tasks",
        json=page(
            [
                task(HELLO_ID, "org/hello-world", HELLO_VERSION, name="Say hello"),
                task(GREET_ID, "greet", GREET_VERSION),
            ]
        ),
    )
    traces = [
        {"id": HELLO_TRACE, "task_version_id": HELLO_VERSION},
        {"id": GREET_TRACE, "task_version_id": GREET_VERSION},
        {"id": OLD_TRACE, "task_version_id": OLD_HELLO_VERSION},
    ]
    for trace in traces:
        signed_in.route("api", "GET", f"/v2/trace/{trace['id']}/info", json=trace)
    signed_in.route("api", "GET", f"/v2/jobs/{JOB_ID}/traces", json=page(traces))
    signed_in.route(
        "api", "GET", f"/v2/projects/{PROJECT_ID}", json={"id": PROJECT_ID, "name": "research"}
    )
    signed_in.route("api", "POST", "/v2/tasks/copy", handler=copied)
    return signed_in


def test_tasks_and_chosen_rollouts_are_copied_into_an_existing_taskset(
    platform: FakeServices, hud: Hud
) -> None:
    result = hud(
        "task",
        "copy",
        SOURCE_ID,
        TARGET_ID,
        "-t",
        HELLO_ID.upper(),
        "-t",
        GREET_ID.replace("-", ""),
        "-r",
        f"{{{HELLO_TRACE}}}",
        "--job",
        JOB_ID.upper(),
        "--comments",
        "--yes",
        "--json",
    )

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasks/copy") == [
        {
            "task_ids": [HELLO_ID, GREET_ID],
            "target_taskset_id": TARGET_ID,
            "include_traces": False,
            "include_comments": True,
            "include_review_state": False,
            "on_slug_conflict": "fail",
            "trace_ids": [HELLO_TRACE, GREET_TRACE],
        }
    ]
    assert (result.json["create_target"], result.json["rollouts_copied"]) == (False, 2)


def test_a_target_name_no_taskset_has_is_created(platform: FakeServices, hud: Hud) -> None:
    platform.route(
        "api",
        "GET",
        "/v2/tasksets",
        handler=lambda request: Reply(
            json=page(
                [{"id": SOURCE_ID, "name": "tb2"}] if request.query["name"] == ["tb2"] else []
            )
        ),
    )
    platform.route(
        "api", "POST", "/v2/tasksets", json={"id": CREATED_ID, "name": "tb2-v2", "can_edit": True}
    )

    result = hud(
        "task",
        "copy",
        "tb2",
        "TB2 v2",
        "-t",
        "org/hello-world",
        "-r",
        "all",
        "--review-state",
        "--number-duplicates",
        "--yes",
        "--json",
    )

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasksets") == [
        {"name": "TB2 v2", "project_id": None}
    ]
    assert platform.bodies("api", "POST", "/v2/tasks/copy") == [
        {
            "task_ids": [HELLO_ID],
            "target_taskset_id": CREATED_ID,
            "include_traces": True,
            "include_comments": False,
            "include_review_state": True,
            "on_slug_conflict": "suffix",
        }
    ]
    assert (result.json["target"], result.json["create_target"]) == ("tb2-v2", True)


def test_refused_tasks_are_listed_and_the_rest_are_copied_with_exit_1(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "POST",
        "/v2/tasks/copy",
        handler=lambda request: copied(request, frozenset({GREET_ID})),
    )

    result = hud("task", "copy", SOURCE_ID, TARGET_ID, "--yes", "--json")

    assert result.exit_code == 1, result
    assert [item["source_task_id"] for item in result.json["copied"]] == [HELLO_ID]
    assert [item["task_id"] for item in result.json["failures"]] == [GREET_ID]
    assert "The target has this slug" in result.stdout


def test_tasks_go_in_batches_of_500_and_a_failed_batch_is_not_retried(
    platform: FakeServices, hud: Hud
) -> None:
    tasks = [
        task(f"44444444-0000-4000-8000-{index:012d}", f"task-{index}", f"v-{index}")
        for index in range(1, 501)
    ]
    platform.route(
        "api",
        "GET",
        f"/v2/tasksets/{SOURCE_ID}/tasks",
        json=page([*tasks, task(HELLO_ID, "org/hello-world", HELLO_VERSION)]),
    )
    platform.route(
        "api",
        "POST",
        "/v2/tasks/copy",
        Reply(
            json={
                "copied": [{"source_task_id": t["id"], "task_id": t["id"]} for t in tasks],
                "failures": [],
                "environments": [],
                "traces_copied": 0,
                "comments_copied": 0,
            }
        ),
        Reply(status=503, json={"detail": "Service unavailable"}),
    )

    result = hud("task", "copy", SOURCE_ID, TARGET_ID, "-r", HELLO_TRACE, "--yes", "--json")

    assert result.exit_code != 0, result
    first, second = platform.bodies("api", "POST", "/v2/tasks/copy")
    assert (len(first["task_ids"]), "trace_ids" in first) == (500, False)
    assert (second["task_ids"], second["trace_ids"]) == ([HELLO_ID], [HELLO_TRACE])
    assert "500 of 501 tasks were copied" in result.json["suggestion"]
    assert f"/tasksets/{TARGET_ID}" in result.json["suggestion"]


def test_a_dry_run_or_an_unconfirmed_copy_changes_nothing(platform: FakeServices, hud: Hud) -> None:
    platform.route("api", "GET", "/v2/tasksets", json=page([]))

    planned = hud("task", "copy", SOURCE_ID, "tb2-new", "-r", HELLO_TRACE, "--dry-run", "--json")
    unconfirmed = hud("task", "copy", SOURCE_ID, TARGET_ID, "--json")

    assert planned.exit_code == 0, planned
    assert (planned.json["create_target"], planned.json["rollouts"]) == (True, [HELLO_TRACE])
    assert "--yes" in unconfirmed.json["suggestion"]
    assert platform.requests("api", "POST") == []


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        ([TARGET_ID, "-t", "Say hello"], "has no task Say hello"),
        ([TARGET_ID, "-r", OLD_TRACE], "did not run on the latest version of a task being copied"),
        ([TARGET_ID, "-t", "greet", "-r", HELLO_TRACE], "did not run on the latest version"),
        ([TARGET_ID, "-r", "all", "--job", JOB_ID], "--rollout all already copies every rollout"),
        ([TARGET_ID, "-r", "ALL"], "--rollout takes an ID, not 'ALL'"),
        ([TARGET_ID, "--project", PROJECT_ID], "is in another Project"),
        ([SOURCE_ID], "The source and target are the same taskset"),
        ([LOCKED_ID], "You cannot edit taskset 'read-only'"),
    ],
    ids=[
        "display-name",
        "old-rollout",
        "task-not-copied",
        "all-and-job",
        "bad-id",
        "project",
        "same-taskset",
        "read-only",
    ],
)
def test_nothing_is_copied_when_the_request_is_refused_up_front(
    argv: list[str], error: str, platform: FakeServices, hud: Hud
) -> None:
    result = hud("task", "copy", SOURCE_ID, *argv, "--yes", "--json")

    assert result.exit_code != 0, result
    assert error in result.json["message"]
    assert platform.requests("api", "POST") == []
