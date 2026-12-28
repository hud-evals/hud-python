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
HELLO_VERSION = "33333333-0000-4000-8000-000000000001"
GREET_VERSION = "33333333-0000-4000-8000-000000000002"
OLD_HELLO_VERSION = "33333333-0000-4000-8000-000000000003"
JOB_ID = "aaaaaaaa-0000-4000-8000-000000000001"
HELLO_TRACE = "22222222-0000-4000-8000-000000000001"
GREET_TRACE = "22222222-0000-4000-8000-000000000002"
OLD_TRACE = "22222222-0000-4000-8000-000000000003"
LIVE_TRACE = "22222222-0000-4000-8000-000000000004"
OTHER_TRACE = "22222222-0000-4000-8000-000000000005"
SECOND_OLD_TRACE = "22222222-0000-4000-8000-000000000006"


def task_id(index: int) -> str:
    return f"11111111-0000-4000-8000-{index:012d}"


def page(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "total": len(items), "limit": 1000, "offset": 0}


def trace(
    trace_id: str, task: str | None, version: str, status: str = "completed"
) -> dict[str, Any]:
    return {"id": trace_id, "status": status, "task_id": task, "task_version_id": version}


def job_trace(trace_id: str, slug: str, version: str, status: str = "completed") -> dict[str, Any]:
    return {"id": trace_id, "status": status, "task_slug": slug, "task_version_id": version}


def copied(request: Request, refused: frozenset[str] = frozenset()) -> Reply:
    body = request.json
    ids = body["task_ids"]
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
                    "reason": "A task with this slug already exists in the target",
                }
                for tid in ids
                if tid in refused
            ],
            "environments": [],
            "traces_copied": len(body.get("trace_ids") or []),
            "comments_copied": 0,
        }
    )


def many_tasks(platform: FakeServices, count: int) -> list[dict[str, Any]]:
    tasks = [
        {"id": task_id(index), "name": f"task-{index}", "external_id": f"task-{index}"}
        for index in range(1, count + 1)
    ]
    platform.route("api", "GET", f"/v2/tasksets/{SOURCE_ID}/tasks", json=page(tasks))
    return tasks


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
                {
                    "id": HELLO_ID,
                    "name": "Say hello",
                    "external_id": "org/hello-world",
                    "latest_version_id": HELLO_VERSION,
                },
                {
                    "id": GREET_ID,
                    "name": "greet",
                    "external_id": "greet",
                    "latest_version_id": GREET_VERSION,
                },
            ]
        ),
    )
    for row in [
        trace(HELLO_TRACE, HELLO_ID, HELLO_VERSION),
        trace(GREET_TRACE, GREET_ID, GREET_VERSION),
        trace(OLD_TRACE, HELLO_ID, OLD_HELLO_VERSION),
        trace(LIVE_TRACE, HELLO_ID, HELLO_VERSION, status="running"),
        trace(OTHER_TRACE, "11111111-0000-4000-8000-000000000099", HELLO_VERSION),
    ]:
        signed_in.route("api", "GET", f"/v2/trace/{row['id']}/info", json=row)
    signed_in.route("api", "GET", f"/v2/jobs/{JOB_ID}", json={"id": JOB_ID, "name": "nightly"})
    signed_in.route(
        "api",
        "GET",
        f"/v2/jobs/{JOB_ID}/traces",
        json=page(
            [
                job_trace(HELLO_TRACE, "org/hello-world", HELLO_VERSION),
                job_trace(GREET_TRACE, "greet", GREET_VERSION),
                job_trace(OTHER_TRACE, "elsewhere", "33333333-0000-4000-8000-000000000099"),
            ]
        ),
    )
    signed_in.route("api", "POST", "/v2/tasks/copy", handler=copied)
    return signed_in


def test_every_task_is_copied_into_an_existing_taskset(platform: FakeServices, hud: Hud) -> None:
    result = hud("copy", SOURCE_ID, TARGET_ID, "--yes", "--json")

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
    assert (result.json["target_id"], result.json["create_target"]) == (TARGET_ID, False)
    assert [item["source_task_id"] for item in result.json["copied"]] == [HELLO_ID, GREET_ID]
    assert (result.json["rollouts"], result.json["failures"]) == ([], [])


def test_chosen_tasks_go_into_a_taskset_created_by_name(platform: FakeServices, hud: Hud) -> None:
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
        "api",
        "POST",
        "/v2/tasksets",
        json={"id": CREATED_ID, "name": "tb2-hard-v2", "can_edit": True},
    )

    result = hud(
        "copy",
        "tb2",
        "TB2 Hard v2",
        "-t",
        "org/hello-world",
        "-t",
        GREET_ID,
        "-r",
        "all",
        "--comments",
        "--review-state",
        "--number-duplicates",
        "--yes",
        "--json",
    )

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasksets") == [
        {"name": "TB2 Hard v2", "project_id": None}
    ]
    assert platform.bodies("api", "POST", "/v2/tasks/copy") == [
        {
            "task_ids": [HELLO_ID, GREET_ID],
            "target_taskset_id": CREATED_ID,
            "include_traces": True,
            "include_comments": True,
            "include_review_state": True,
            "on_slug_conflict": "suffix",
        }
    ]
    assert (result.json["create_target"], result.json["target"]) == (True, "tb2-hard-v2")
    assert result.json["rollouts"] == "all"


def test_chosen_rollouts_go_with_their_tasks(platform: FakeServices, hud: Hud) -> None:
    result = hud(
        "copy", SOURCE_ID, TARGET_ID, "-r", HELLO_TRACE, "--job", JOB_ID, "--yes", "--json"
    )

    assert result.exit_code == 0, result
    (body,) = platform.bodies("api", "POST", "/v2/tasks/copy")
    assert body["task_ids"] == [HELLO_ID, GREET_ID]
    assert body["trace_ids"] == [HELLO_TRACE, GREET_TRACE]
    assert body["include_traces"] is False
    assert (result.json["rollouts"], result.json["rollouts_copied"]) == (
        [HELLO_TRACE, GREET_TRACE],
        2,
    )


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        pytest.param(["-r", OLD_TRACE], "ran on an older version of org/hello-world", id="old"),
        pytest.param(["-r", LIVE_TRACE], "has not ended", id="live"),
        pytest.param(["-r", OTHER_TRACE], "is not a rollout of a task in tb2", id="elsewhere"),
        pytest.param(
            ["-t", "greet", "-r", HELLO_TRACE],
            "org/hello-world, which is not being copied",
            id="task-not-copied",
        ),
        pytest.param(["-r", "all", "-r", HELLO_TRACE], "--rollout all", id="all-and-id"),
        pytest.param(["-r", "all", "--job", JOB_ID], "--rollout all", id="all-and-job"),
        pytest.param(["-r", "ALL"], "--rollout takes a rollout (trace) ID or 'all'", id="bad-id"),
        pytest.param(["--job", "nightly"], "--job takes a job ID, not 'nightly'", id="bad-job"),
    ],
)
def test_a_rollout_that_cannot_come_along_refuses_the_copy(
    platform: FakeServices, hud: Hud, argv: list[str], error: str
) -> None:
    result = hud("copy", SOURCE_ID, TARGET_ID, *argv, "--yes", "--json")

    assert result.exit_code != 0, result
    assert error in result.json["message"]
    assert platform.requests("api", "POST") == []


def test_a_job_rollout_on_an_older_version_refuses_the_copy(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "GET",
        f"/v2/jobs/{JOB_ID}/traces",
        json=page(
            [
                job_trace(OLD_TRACE, "Say hello", OLD_HELLO_VERSION),
                job_trace(SECOND_OLD_TRACE, "Say hello", OLD_HELLO_VERSION),
            ]
        ),
    )

    result = hud("copy", SOURCE_ID, TARGET_ID, "--job", JOB_ID, "--yes", "--json")

    assert result.exit_code != 0, result
    message = result.json["message"]
    assert message.startswith("2 chosen rollouts cannot be copied"), message
    assert f"{OLD_TRACE} (job nightly) ran on an older version of org/hello-world" in message
    assert len(platform.requests("api", "GET", "/v2/trace/{trace_id}/info")) == 1
    assert platform.requests("api", "POST") == []


def test_a_dry_run_or_an_unconfirmed_copy_changes_nothing(platform: FakeServices, hud: Hud) -> None:
    platform.route("api", "GET", "/v2/tasksets", json=page([]))

    planned = hud("copy", SOURCE_ID, "tb2-new", "-r", HELLO_TRACE, "--dry-run", "--json")
    unconfirmed = hud("copy", SOURCE_ID, "tb2-new", "--json")

    assert planned.exit_code == 0, planned
    assert planned.json["create_target"] is True
    assert (planned.json["task_count"], planned.json["rollouts"]) == (2, [HELLO_TRACE])
    assert unconfirmed.exit_code != 0, unconfirmed
    assert "--yes" in unconfirmed.json["suggestion"]
    assert platform.requests("api", "POST") == []


def test_refused_tasks_are_listed_and_the_rest_are_copied_with_exit_1(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "POST",
        "/v2/tasks/copy",
        handler=lambda request: copied(request, frozenset({GREET_ID})),
    )

    result = hud("copy", SOURCE_ID, TARGET_ID, "--yes", "--json")

    assert result.exit_code == 1, result
    assert [item["source_task_id"] for item in result.json["copied"]] == [HELLO_ID]
    assert [(item["slug"], item["code"]) for item in result.json["failures"]] == [
        ("greet", "slug_conflict")
    ]


def test_tasks_and_their_rollouts_are_copied_in_batches_of_500(
    platform: FakeServices, hud: Hud
) -> None:
    tasks = many_tasks(platform, 501)
    last = {**tasks[-1], "latest_version_id": HELLO_VERSION}
    platform.route("api", "GET", f"/v2/tasksets/{SOURCE_ID}/tasks", json=page([*tasks[:-1], last]))
    platform.route(
        "api",
        "GET",
        f"/v2/trace/{HELLO_TRACE}/info",
        json=trace(HELLO_TRACE, last["id"], HELLO_VERSION),
    )

    result = hud("copy", SOURCE_ID, TARGET_ID, "-r", HELLO_TRACE, "--yes", "--json")

    assert result.exit_code == 0, result
    first, second = platform.bodies("api", "POST", "/v2/tasks/copy")
    assert (len(first["task_ids"]), "trace_ids" in first) == (500, False)
    assert (second["task_ids"], second["trace_ids"]) == ([last["id"]], [HELLO_TRACE])
    assert (len(result.json["copied"]), result.json["rollouts_copied"]) == (501, 1)


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        pytest.param(400, "The failed request copied none of its 500 tasks.", id="refused"),
        pytest.param(
            503,
            "Whether the 500 tasks in the failed request were copied is unknown.",
            id="unknown",
        ),
    ],
)
def test_a_failed_batch_reports_what_was_copied_and_is_not_retried(
    platform: FakeServices, hud: Hud, status: int, outcome: str
) -> None:
    many_tasks(platform, 1001)
    calls: list[Request] = []

    def second_batch_fails(request: Request) -> Reply:
        calls.append(request)
        if len(calls) == 2:
            return Reply(status=status, json={"detail": "Copy failed"})
        return copied(request)

    platform.route("api", "POST", "/v2/tasks/copy", handler=second_batch_fails)

    result = hud("copy", SOURCE_ID, TARGET_ID, "--yes", "--json")

    assert result.exit_code != 0, result
    warning = " ".join(result.stderr.split())
    assert "Copied 500 tasks into tb2-hard before a request failed." in warning
    assert outcome in warning
    assert "1 task not attempted." in warning
    assert len(calls) == 2
    assert f"/tasksets/{TARGET_ID}" in result.json["suggestion"]
    assert "Retry" not in result.json["suggestion"]


def test_an_unreadable_reply_is_reported_as_an_unknown_outcome(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "POST",
        "/v2/tasks/copy",
        Reply(body="<html>gateway</html>", content_type="text/html"),
    )

    result = hud("copy", SOURCE_ID, TARGET_ID, "--yes", "--json")

    assert result.exit_code != 0, result
    assert "Whether the 2 tasks in the failed request were copied is unknown." in " ".join(
        result.stderr.split()
    )
    assert len(platform.requests("api", "POST", "/v2/tasks/copy")) == 1


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        pytest.param([TARGET_ID, "-t", "Say hello"], "has no task 'Say hello'", id="name-not-slug"),
        pytest.param([SOURCE_ID], "the same taskset", id="same-taskset"),
        pytest.param([LOCKED_ID], "cannot edit taskset 'read-only'", id="read-only"),
        pytest.param([TARGET_ID, "--project", "other"], "--project only places", id="project"),
    ],
)
def test_nothing_is_copied_when_the_request_is_refused_up_front(
    platform: FakeServices, hud: Hud, argv: list[str], error: str
) -> None:
    result = hud("copy", SOURCE_ID, *argv, "--yes", "--json")

    assert result.exit_code != 0, result
    assert error in result.json["message"]
    assert platform.requests("api", "POST") == []
