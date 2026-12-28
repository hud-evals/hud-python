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
HELLO_ID = "11111111-0000-4000-8000-000000000001"
GREET_ID = "11111111-0000-4000-8000-000000000002"


def task_id(index: int) -> str:
    return f"11111111-0000-4000-8000-{index:012d}"


def page(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "total": len(items), "limit": 1000, "offset": 0}


def copied(request: Request, refused: frozenset[str] = frozenset()) -> Reply:
    ids = request.json["task_ids"]
    return Reply(
        json={
            "copied": [
                {"source_task_id": tid, "task_id": tid.replace("11111111", "99999999")}
                for tid in ids
                if tid not in refused
            ],
            "failures": [
                {
                    "task_id": tid,
                    "code": "slug_conflict",
                    "reason": "The target taskset already has a task with this slug",
                }
                for tid in ids
                if tid in refused
            ],
            "environments": [],
            "traces_copied": 2 * len(ids),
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
                {"id": HELLO_ID, "name": "hello", "external_id": "hello-world"},
                {"id": GREET_ID, "name": "greet", "external_id": "greet"},
            ]
        ),
    )
    signed_in.route("api", "POST", "/v2/tasks/copy", handler=copied)
    return signed_in


def test_every_task_is_copied_into_an_existing_taskset(platform: FakeServices, hud: Hud) -> None:
    result = hud("copy", SOURCE_ID, "--to", TARGET_ID, "--json")

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasks/copy") == [
        {
            "task_ids": [HELLO_ID, GREET_ID],
            "target_taskset_id": TARGET_ID,
            "include_traces": False,
            "include_comments": False,
            "include_review_state": False,
            "on_slug_conflict": "fail",
        }
    ]
    assert result.json["taskset_id"] == TARGET_ID
    assert result.json["created"] is False
    assert [item["source_task_id"] for item in result.json["copied"]] == [HELLO_ID, GREET_ID]
    assert result.json["failures"] == []


def test_chosen_tasks_go_into_a_taskset_created_by_name(platform: FakeServices, hud: Hud) -> None:
    platform.route("api", "GET", "/v2/tasksets", json=page([]))
    platform.route(
        "api",
        "POST",
        "/v2/tasksets",
        json={"id": CREATED_ID, "name": "tb2-hard-v2", "can_edit": True},
    )

    result = hud(
        "copy",
        SOURCE_ID,
        "--to",
        "TB2 Hard v2",
        "-t",
        "greet",
        "--runs",
        "--comments",
        "--review-state",
        "--number-duplicates",
        "--json",
    )

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasksets") == [
        {"name": "tb2-hard-v2", "project_id": None}
    ]
    assert platform.bodies("api", "POST", "/v2/tasks/copy") == [
        {
            "task_ids": [GREET_ID],
            "target_taskset_id": CREATED_ID,
            "include_traces": True,
            "include_comments": True,
            "include_review_state": True,
            "on_slug_conflict": "suffix",
        }
    ]
    assert (result.json["created"], result.json["traces_copied"]) == (True, 2)


def test_refused_tasks_are_listed_and_the_rest_are_copied_with_exit_1(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "POST",
        "/v2/tasks/copy",
        handler=lambda request: copied(request, frozenset({GREET_ID})),
    )

    result = hud("copy", SOURCE_ID, "--to", TARGET_ID, "--json")

    assert result.exit_code == 1, result
    assert [item["source_task_id"] for item in result.json["copied"]] == [HELLO_ID]
    assert [(item["task_id"], item["code"]) for item in result.json["failures"]] == [
        (GREET_ID, "slug_conflict")
    ]


def test_tasks_are_copied_in_batches_of_500(platform: FakeServices, hud: Hud) -> None:
    tasks = [{"id": task_id(index), "name": f"task-{index}"} for index in range(1, 502)]
    platform.route("api", "GET", f"/v2/tasksets/{SOURCE_ID}/tasks", json=page(tasks))

    result = hud("copy", SOURCE_ID, "--to", TARGET_ID, "--json")

    assert result.exit_code == 0, result
    batches = [body["task_ids"] for body in platform.bodies("api", "POST", "/v2/tasks/copy")]
    assert [len(batch) for batch in batches] == [500, 1]
    assert [tid for batch in batches for tid in batch] == [task["id"] for task in tasks]
    assert (len(result.json["copied"]), result.json["traces_copied"]) == (501, 1002)


def test_a_failed_batch_reports_what_was_already_copied(platform: FakeServices, hud: Hud) -> None:
    tasks = [{"id": task_id(index), "name": f"task-{index}"} for index in range(1, 502)]
    platform.route("api", "GET", f"/v2/tasksets/{SOURCE_ID}/tasks", json=page(tasks))
    calls: list[Request] = []

    def first_batch_only(request: Request) -> Reply:
        calls.append(request)
        if len(calls) > 1:
            return Reply(status=503, json={"detail": "The server is at capacity"})
        return copied(request)

    platform.route("api", "POST", "/v2/tasks/copy", handler=first_batch_only)

    result = hud("copy", SOURCE_ID, "--to", TARGET_ID)

    assert result.exit_code != 0, result
    assert (
        "Copied 500 tasks into tb2-hard before a request failed; 1 task not attempted."
        in " ".join(result.stderr.split())
    )
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        pytest.param(["--to", TARGET_ID, "-t", "missing"], "has no task 'missing'", id="no-task"),
        pytest.param(["--to", SOURCE_ID], "already in that taskset", id="same-taskset"),
        pytest.param(["--to", LOCKED_ID], "cannot edit taskset 'read-only'", id="read-only"),
        pytest.param(
            ["--to", TARGET_ID, "--project", "other"], "--project only places", id="project"
        ),
    ],
)
def test_nothing_is_copied_when_the_request_is_refused_up_front(
    platform: FakeServices, hud: Hud, argv: list[str], error: str
) -> None:
    result = hud("copy", SOURCE_ID, *argv, "--json")

    assert result.exit_code != 0, result
    assert error in result.json["message"]
    assert platform.requests("api", "POST", "/v2/tasks/copy") == []
