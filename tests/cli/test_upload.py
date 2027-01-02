from __future__ import annotations

import io
import json
import tarfile
import zipfile
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from harbor.publisher.packager import Packager

from tests.conftest import write_files
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from tests.conftest import Hud
    from tests.fixtures.services import FakeServices, Request

TASKSET_ID = "eeeeeeee-0000-4000-8000-000000000001"
PROJECT_ID = "dddddddd-0000-4000-8000-000000000001"
BUILD_ID = "bbbbbbbb-0000-4000-8000-000000000001"
ENVIRONMENT_ID = "aaaaaaaa-0000-4000-8000-000000000001"
TASK_ID = "cccccccc-0000-4000-8000-000000000001"
JOB_ID = "99999999-0000-4000-8000-000000000001"
TRACE_ID = "88888888-0000-4000-8000-000000000001"
TASK = {
    "tasks/hello/task.toml": "version = '1.0'\n",
    "tasks/hello/instruction.md": "Say hello.\n",
    "tasks/hello/environment/Dockerfile": "FROM ubuntu:24.04\n",
    "tasks/hello/tests/test.sh": "exit 0\n",
}
TRAJECTORY = {"schema_version": "ATIF-v1.4", "steps": [{"step_id": 1, "message": "hello"}]}


def digest(hud: Hud) -> str:
    content_hash, _ = Packager.compute_content_hash(hud.cwd / "tasks" / "hello")
    return f"sha256:{content_hash}"


def write_job(hud: Hud, *, lock_digest: str) -> None:
    trial = {
        "id": str(uuid5(NAMESPACE_URL, "hello__1")),
        "task_name": "org/hello",
        "trial_name": "hello__1",
        "trial_uri": "file:///jobs/run-1/hello__1",
        "task_id": {"path": "tasks/hello"},
        "task_checksum": "0" * 64,
        "config": {"task": {"path": "tasks/hello"}, "agent": {"model_name": "gpt-test"}},
        "agent_info": {"name": "oracle", "version": "1.0"},
        "verifier_result": {"rewards": {"reward": 1.0}},
        "started_at": "2026-10-01T00:00:00Z",
        "finished_at": "2026-10-01T00:05:00Z",
    }
    lock = {
        "task": {"name": "org/hello", "type": "local", "digest": lock_digest},
        "agent": {},
        "environment": {},
        "verifier": {},
    }
    job = {
        "id": str(uuid5(NAMESPACE_URL, "run-1")),
        "started_at": "2026-10-01T00:00:00Z",
        "n_total_trials": 1,
        "stats": {},
    }
    write_files(
        hud.cwd,
        {
            "jobs/run-1/result.json": json.dumps(job),
            "jobs/run-1/config.json": json.dumps({"job_name": "nightly"}),
            "jobs/run-1/hello__1/result.json": json.dumps(trial),
            "jobs/run-1/hello__1/lock.json": json.dumps(lock),
            "jobs/run-1/hello__1/agent/trajectory.json": json.dumps(TRAJECTORY),
        },
    )


def uploaded_tasks(request: Request) -> Reply:
    tasks = [{"task_id": TASK_ID, "outcome": "created"} for _ in request.json["tasks"]]
    return Reply(json={"tasks": tasks})


@pytest.fixture
def platform(signed_in: FakeServices, hud: Hud) -> FakeServices:
    write_files(hud.cwd, TASK)
    write_job(hud, lock_digest=digest(hud))
    taskset = {"id": TASKSET_ID, "name": "tb2", "project_id": PROJECT_ID, "can_edit": True}
    signed_in.route("api", "GET", "/v2/tasksets", json={"items": [taskset], "total": 1})
    signed_in.route("api", "GET", f"/v2/tasksets/{TASKSET_ID}", json=taskset)
    signed_in.route(
        "api",
        "POST",
        "/v2/builds/upload-url",
        json={
            "build_id": BUILD_ID,
            "upload_url": f"{signed_in.url('api')}/storage/{BUILD_ID}?signature=secret",
        },
    )
    signed_in.route("api", "PUT", "/storage/{id}", json={})
    signed_in.route(
        "api",
        "POST",
        "/v2/builds/register",
        json={
            "id": BUILD_ID,
            "registry_id": ENVIRONMENT_ID,
            "version": 1,
            "outcome": "created",
            "status": "UPLOADED",
        },
    )
    signed_in.route("api", "POST", "/v2/builds/trigger", json={})
    signed_in.route("api", "POST", "/v2/builds/lookup", json={"builds": []})
    signed_in.route("api", "POST", "/v2/tasks/upload", handler=uploaded_tasks)
    signed_in.route(
        "api",
        "POST",
        "/v2/jobs/import",
        json={
            "job_id": JOB_ID,
            "status": "running",
            "traces": [{"trace_id": TRACE_ID, "status": "running"}],
        },
    )
    signed_in.route("api", "POST", "/v2/jobs/import/{job}/traces/{trace}/trajectory", json={})
    signed_in.route("api", "POST", "/v2/jobs/import/{job}/traces/{trace}/finish", json={})
    signed_in.route("api", "POST", "/v2/jobs/import/{job}/finish", json={"status": "completed"})
    return signed_in


def archive_files(services: FakeServices) -> dict[str, bytes]:
    (upload,) = services.requests("api", "PUT", "/storage/{id}")
    with tarfile.open(fileobj=io.BytesIO(upload.body), mode="r:gz") as archive:
        return {
            member.name: extracted.read()
            for member in archive.getmembers()
            if (extracted := archive.extractfile(member)) is not None
        }


def statuses(report: dict[str, Any]) -> dict[str, str]:
    return {
        **{task["name"]: task["status"] for task in report["tasks"]},
        **{trial["path"]: trial["status"] for job in report["jobs"] for trial in job["trials"]},
    }


def test_task_and_job_folders_become_a_task_and_a_job_through_the_platform_api(
    platform: FakeServices, hud: Hud
) -> None:
    result = hud("upload", "tasks", "jobs", "--taskset", "tb2", "--yes", "--json")

    assert result.exit_code == 0, result
    assert statuses(result.json["report"]) == {
        "hello": "imported",
        "jobs/run-1/hello__1": "imported",
    }
    assert archive_files(platform) == {
        name.removeprefix("tasks/hello/"): text.encode() for name, text in TASK.items()
    }
    (upload,) = platform.requests("api", "PUT", "/storage/{id}")
    assert upload.bearer is None
    assert platform.bodies("api", "POST", "/v2/builds/register") == [
        {
            "name": "hello",
            "external_id": "harbor:hello",
            "build_id": BUILD_ID,
            "project_id": PROJECT_ID,
            "content_digest": digest(hud),
        }
    ]
    assert platform.bodies("api", "POST", "/v2/builds/trigger") == [
        {"source": "direct", "registry_id": ENVIRONMENT_ID, "build_id": BUILD_ID}
    ]
    assert platform.bodies("api", "POST", "/v2/tasks/upload") == [
        {
            "taskset_id": TASKSET_ID,
            "tasks": [{"name": "hello", "external_id": "hello", "build_id": BUILD_ID}],
        }
    ]
    (started,) = platform.bodies("api", "POST", "/v2/jobs/import")
    assert (started["external_id"], started["name"]) == (
        f"harbor:{uuid5(NAMESPACE_URL, 'run-1')}",
        "nightly",
    )
    assert [
        (trace["task_digest"], trace["model"], trace["agent"]) for trace in started["traces"]
    ] == [(digest(hud), "gpt-test", {"name": "oracle", "version": "1.0"})]
    trace = f"/v2/jobs/import/{JOB_ID}/traces/{TRACE_ID}"
    assert platform.bodies("api", "POST", f"{trace}/trajectory") == [TRAJECTORY]
    (finished,) = platform.bodies("api", "POST", f"{trace}/finish")
    assert (finished["status"], finished["reward"]) == ("completed", 1.0)
    assert len(platform.requests("api", "POST", f"/v2/jobs/import/{JOB_ID}/finish")) == 1


def test_a_zip_of_the_folders_imports_the_same_task_and_trial(
    platform: FakeServices, hud: Hud
) -> None:
    bundle = hud.cwd / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for path in sorted((hud.cwd / "tasks").rglob("*")) + sorted((hud.cwd / "jobs").rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(hud.cwd).as_posix())

    result = hud("upload", "bundle.zip", "--taskset", "tb2", "--yes", "--json")

    assert result.exit_code == 0, result
    assert statuses(result.json["report"]) == {
        "hello": "imported",
        "jobs/run-1/hello__1": "imported",
    }


def test_a_task_folder_hud_refuses_is_reported_and_its_trials_are_left_out(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api", "POST", "/v2/builds/register", status=422, json={"detail": "bad environment"}
    )

    result = hud("upload", "tasks", "jobs", "--taskset", "tb2", "--yes", "--json")

    assert result.exit_code == 0, result
    assert statuses(result.json["report"]) == {
        "hello": "failed",
        "jobs/run-1/hello__1": "skipped",
    }
    assert platform.requests("api", "POST", "/v2/tasks/upload") == []
    assert platform.requests("api", "POST", "/v2/jobs/import") == []


def test_an_import_hud_stops_fails_and_reports_the_step_it_stopped_at(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route("api", "POST", "/v2/tasks/upload", status=400, json={"detail": "no"})

    result = hud("upload", "tasks", "jobs", "--taskset", "tb2", "--yes", "--json")

    assert result.exit_code == 1, result
    report = result.json["report"]
    assert report["error"] == {
        "step": "add the tasks to the taskset",
        "message": "Request failed: no",
    }
    assert statuses(report) == {"hello": "skipped"}
    assert platform.requests("api", "POST", "/v2/jobs/import") == []


def test_a_trial_of_a_task_neither_given_nor_in_hud_is_left_out(
    platform: FakeServices, hud: Hud
) -> None:
    write_job(hud, lock_digest="sha256:" + "1" * 64)

    result = hud("upload", "jobs", "--taskset", "tb2", "--yes", "--json")

    assert result.exit_code == 0, result
    [job] = result.json["report"]["jobs"]
    assert (job["status"], job["trials"][0]["status"]) == ("skipped", "skipped")
    assert (
        "neither a task folder that was given nor a Harbor task in HUD"
        in (job["trials"][0]["reason"])
    )
    assert platform.bodies("api", "POST", "/v2/builds/lookup") == [
        {"content_digests": ["sha256:" + "1" * 64]}
    ]


def test_folders_with_nothing_importable_are_refused_before_anything_is_sent(
    signed_in: FakeServices, hud: Hud
) -> None:
    write_files(hud.cwd, {"tasks/broken/task.toml": "version = '1.0'\n"})
    signed_in.route("api", "GET", "/v2/tasksets", json={"items": [], "total": 0})

    result = hud("upload", "tasks", "--taskset", "tb2", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert [r for r in signed_in.requests("api") if r.method != "GET"] == []


@pytest.mark.parametrize(
    ("flags", "linked"), [([], False), (["--link"], True)], ids=["kept", "linked"]
)
def test_an_import_into_an_existing_taskset_creates_none_and_links_only_when_asked(
    flags: list[str], *, linked: bool, platform: FakeServices, hud: Hud
) -> None:
    result = hud("upload", "tasks", "--taskset", "tb2", *flags, "--yes", "--json")

    assert (result.exit_code, result.json["taskset"]["created"]) == (0, False), result
    assert platform.requests("api", "POST", "/v2/tasksets") == []
    link = hud.cwd / ".hud" / "config.json"
    assert (link.exists() and json.loads(link.read_text())["taskset_id"] == TASKSET_ID) is linked


def test_a_new_taskset_name_creates_the_taskset_it_imports_into(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route("api", "GET", "/v2/tasksets", json={"items": [], "total": 0})
    platform.route(
        "api", "POST", "/v2/tasksets", json={"id": TASKSET_ID, "name": "tb3", "can_edit": True}
    )

    result = hud("upload", "tasks", "--taskset", "TB3", "--yes", "--json")

    assert result.exit_code == 0, result
    assert platform.bodies("api", "POST", "/v2/tasksets")[0]["name"] == "tb3"
    assert platform.bodies("api", "POST", "/v2/tasks/upload")[0]["taskset_id"] == TASKSET_ID
