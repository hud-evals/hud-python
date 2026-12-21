from __future__ import annotations

import io
import json
import tarfile
import zipfile
from typing import TYPE_CHECKING, Any

import pytest

from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud
    from tests.fixtures.services import FakeServices

TASKSET_ID = "eeeeeeee-0000-4000-8000-000000000001"
JOB_ID = "aaaaaaaa-0000-4000-8000-000000000001"
HELLO_ID = "11111111-0000-4000-8000-000000000001"
GREET_ID = "11111111-0000-4000-8000-000000000002"
HELLO_VERSION = "33333333-0000-4000-8000-000000000001"
GREET_VERSION = "33333333-0000-4000-8000-000000000002"
FIRST_TRACE = "22222222-0000-4000-8000-000000000001"
ORACLE_TRACE = "22222222-0000-4000-8000-000000000002"
OUTPUT = "bundle.zip"

TASK_FILES = {
    "task.toml": (b"version = '1.0'\n", 0o644),
    "instruction.md": (b"Say hello.\n", 0o644),
    "tests/test.sh": (b"#!/bin/bash\nexit 0\n", 0o755),
}


def tarball(files: dict[str, tuple[bytes, int]], *, link: str | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, (content, mode) in files.items():
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(content), mode
            tar.addfile(info, io.BytesIO(content))
        if link is not None:
            info = tarfile.TarInfo(link)
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
    return buffer.getvalue()


def trial(name: str, *, trajectory: bool) -> dict[str, tuple[bytes, int]]:
    files = {
        f"{name}/config.json": (b"{}", 0o644),
        f"{name}/lock.json": (b"{}", 0o644),
        f"{name}/result.json": (b"{}", 0o644),
        f"{name}/verifier/reward.txt": (b"1.0", 0o644),
    }
    if trajectory:
        files[f"{name}/agent/trajectory.json"] = (b"{}", 0o644)
    return files


def grant(services: FakeServices, name: str, body: bytes) -> dict[str, Any]:
    services.route("api", "GET", f"/storage/{name}", Reply(body=body))
    return {
        "url": f"{services.url('api')}/storage/{name}?signature=secret",
        "method": "GET",
        "headers": {},
        "filename": name,
        "size_bytes": len(body),
        "expires_at": "2026-12-15T12:00:00Z",
        "content_type": "application/gzip",
    }


def archive(trace_id: str, status: str, **fields: Any) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "export_id": f"export-{trace_id}",
        "status": status,
        "created_at": "2026-12-15T10:00:00Z",
        **fields,
    }


def page(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "total": len(items), "limit": 1000, "offset": 0}


def version(system: str | None) -> dict[str, Any]:
    origin = {"system": system, "external_id": "org/hello-world"} if system else None
    return {
        "task": {"id": HELLO_ID, "name": "hello"},
        "version": {"environment": {"id": "env", "name": "hello", "origin": origin}},
    }


def rollout(trace_id: str, status: str, created_at: str) -> dict[str, Any]:
    return {
        "id": trace_id,
        "job_id": JOB_ID,
        "job_name": "nightly run",
        "status": status,
        "created_at": created_at,
        "task_id": HELLO_ID,
        "task_slug": "hello",
        "task_version_id": HELLO_VERSION,
    }


@pytest.fixture
def platform(signed_in: FakeServices) -> FakeServices:
    signed_in.route(
        "api", "GET", f"/v2/tasksets/{TASKSET_ID}", json={"id": TASKSET_ID, "name": "tb2"}
    )
    signed_in.route(
        "api",
        "GET",
        f"/v2/tasksets/{TASKSET_ID}/tasks",
        json=page(
            [
                {
                    "id": HELLO_ID,
                    "name": "hello",
                    "external_id": "org/hello-world",
                    "latest_version_id": HELLO_VERSION,
                },
                {
                    "id": GREET_ID,
                    "name": "Greet the user!",
                    "external_id": None,
                    "latest_version_id": GREET_VERSION,
                },
            ]
        ),
    )
    for task_id, version_id, name in [
        (HELLO_ID, HELLO_VERSION, "hello"),
        (GREET_ID, GREET_VERSION, "greet"),
    ]:
        signed_in.route(
            "api",
            "GET",
            f"/v2/tasks/{task_id}/archive",
            json=grant(signed_in, f"{name}.tar.gz", tarball(TASK_FILES)),
        )
        signed_in.route(
            "api", "GET", f"/v2/tasks/{task_id}/versions/{version_id}", json=version("harbor")
        )
    rollouts = [
        rollout(FIRST_TRACE, "completed", "2026-12-15T10:05:00Z"),
        rollout(ORACLE_TRACE, "error", "2026-12-15T10:01:00Z"),
    ]
    for trace in rollouts:
        signed_in.route("api", "GET", f"/v2/trace/{trace['id']}/info", json=trace)
    signed_in.route("api", "GET", f"/v2/jobs/{JOB_ID}", json={"id": JOB_ID, "name": "nightly run"})
    signed_in.route("api", "GET", f"/v2/jobs/{JOB_ID}/traces", json=page(rollouts))
    first = archive(
        FIRST_TRACE,
        "completed",
        archive=grant(signed_in, "hello__1.tar.gz", tarball(trial("hello__1", trajectory=True))),
    )
    oracle = archive(
        ORACLE_TRACE,
        "completed",
        archive=grant(signed_in, "hello__2.tar.gz", tarball(trial("hello__2", trajectory=False))),
    )
    signed_in.route(
        "api",
        "POST",
        "/v2/trace/archives",
        json={"archives": [archive(FIRST_TRACE, "starting"), archive(ORACLE_TRACE, "running")]},
    )
    signed_in.route("api", "GET", f"/v2/trace/{FIRST_TRACE}/archive", json=first)
    signed_in.route("api", "GET", f"/v2/trace/{ORACLE_TRACE}/archive", json=oracle)
    return signed_in


def bundle(path: Path) -> dict[str, tuple[bytes, int]]:
    with zipfile.ZipFile(path) as zipped:
        return {
            info.filename: (zipped.read(info), info.external_attr >> 16)
            for info in zipped.infolist()
        }


def test_tasks_and_a_jobs_rollouts_are_written_as_one_harbor_bundle(
    platform: FakeServices, hud: Hud
) -> None:
    result = hud("download", TASKSET_ID, "--job", JOB_ID, "-o", OUTPUT, "--json")

    assert result.exit_code == 0, result
    files = bundle(hud.cwd / OUTPUT)
    for folder in ["hello-world", "Greet-the-user"]:
        for path, (content, mode) in TASK_FILES.items():
            assert files[f"tasks/{folder}/{path}"] == (content, 0o100000 | mode)
    trials = sorted(path for path in files if path.startswith("jobs/nightly-run/hello__"))
    assert trials == sorted(
        [f"jobs/nightly-run/{path}" for path in trial("hello__1", trajectory=True)]
        + [f"jobs/nightly-run/{path}" for path in trial("hello__2", trajectory=False)]
    )
    assert json.loads(files["jobs/nightly-run/config.json"][0]) == {"job_name": "nightly run"}
    assert json.loads(files["jobs/nightly-run/result.json"][0]) == {
        "id": JOB_ID,
        "started_at": "2026-12-15T10:01:00+00:00",
        "n_total_trials": 2,
        "stats": {},
    }
    assert result.json["format"] == "harbor"
    assert result.json["jobs"] == [{"job_id": JOB_ID, "folder": "nightly-run", "trials": 2}]
    assert result.json["left_out"] == []
    assert "signature" not in result.stdout + result.stderr


def test_chosen_rollouts_are_filed_under_their_job_or_hud_export(
    platform: FakeServices, hud: Hud
) -> None:
    jobless = {**rollout(ORACLE_TRACE, "error", "2026-12-15T10:01:00Z"), "job_id": None}
    platform.route("api", "GET", f"/v2/trace/{ORACLE_TRACE}/info", json=jobless)

    result = hud(
        "download", "-r", FIRST_TRACE, "-r", ORACLE_TRACE, "-r", FIRST_TRACE, "-o", OUTPUT, "--json"
    )

    assert result.exit_code == 0, result
    files = bundle(hud.cwd / OUTPUT)
    assert "jobs/nightly-run/hello__1/agent/trajectory.json" in files
    assert "jobs/hud-export/hello__2/verifier/reward.txt" in files
    assert json.loads(files["jobs/hud-export/config.json"][0]) == {"job_name": "hud-export"}
    assert json.loads(files["jobs/hud-export/result.json"][0])["n_total_trials"] == 1
    assert result.json["jobs"] == [
        {"job_id": JOB_ID, "folder": "nightly-run", "trials": 1},
        {"job_id": None, "folder": "hud-export", "trials": 1},
    ]
    requested = platform.requests("api", "POST", "/v2/trace/archives")
    assert [request.json["trace_ids"] for request in requested] == [[FIRST_TRACE, ORACLE_TRACE]]
    assert platform.requests("api", "GET", "/v2/jobs/{id}") == []


def test_what_hud_cannot_convert_is_listed_and_the_rest_is_saved_with_exit_1(
    platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "GET",
        f"/v2/tasks/{GREET_ID}/archive",
        status=409,
        json={"detail": "The task has no stored source archive"},
    )
    stopped = archive(ORACLE_TRACE, "stopped", summary="ATIF cannot express this trace")
    platform.route("api", "GET", f"/v2/trace/{ORACLE_TRACE}/archive", json=stopped)

    result = hud("download", TASKSET_ID, "--job", JOB_ID, "-o", OUTPUT, "--json")

    assert result.exit_code == 1, result
    assert sorted(
        (item["kind"], item["id"], item["reason"]) for item in result.json["left_out"]
    ) == [
        ("rollout", ORACLE_TRACE, "ATIF cannot express this trace"),
        ("task", GREET_ID, "Request failed: The task has no stored source archive"),
    ]
    files = bundle(hud.cwd / OUTPUT)
    assert {path.split("/")[1] for path in files if path.startswith("tasks/")} == {"hello-world"}
    assert not any("hello__2" in path for path in files)
    assert json.loads(files["jobs/nightly-run/result.json"][0])["n_total_trials"] == 1


def test_when_nothing_can_be_downloaded_the_reasons_are_returned_and_no_zip_is_written(
    platform: FakeServices, hud: Hud
) -> None:
    stopped = archive(FIRST_TRACE, "stopped", summary="ATIF cannot express this trace")
    failed = archive(ORACLE_TRACE, "failed", error="The sandbox did not start")
    platform.route("api", "GET", f"/v2/trace/{FIRST_TRACE}/archive", json=stopped)
    platform.route("api", "GET", f"/v2/trace/{ORACLE_TRACE}/archive", json=failed)

    result = hud("download", "--job", JOB_ID, "-o", OUTPUT, "--json")

    assert result.exit_code == 1, result
    assert result.json["output"] is None
    assert sorted((item["id"], item["reason"]) for item in result.json["left_out"]) == sorted(
        [
            (FIRST_TRACE, "ATIF cannot express this trace"),
            (ORACLE_TRACE, "The sandbox did not start"),
        ]
    )
    assert not (hud.cwd / OUTPUT).exists()


@pytest.mark.parametrize(
    ("argv", "task_id", "version_id", "named"),
    [
        ([TASKSET_ID], GREET_ID, GREET_VERSION, "Greet the user!"),
        (["--job", JOB_ID], HELLO_ID, HELLO_VERSION, "hello"),
        (["--rollout", ORACLE_TRACE], HELLO_ID, HELLO_VERSION, "hello"),
    ],
    ids=["taskset", "job", "rollout"],
)
def test_hud_tasks_are_refused_before_anything_is_downloaded(
    argv: list[str],
    task_id: str,
    version_id: str,
    named: str,
    platform: FakeServices,
    hud: Hud,
) -> None:
    platform.route("api", "GET", f"/v2/tasks/{task_id}/versions/{version_id}", json=version(None))

    result = hud("download", *argv, "-o", OUTPUT, "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert result.json["input"] == {"hud_tasks": [named]}
    assert platform.requests("api", "POST", "/v2/trace/archives") == []
    assert platform.requests("api", "GET", "/v2/tasks/{id}/archive") == []
    assert not (hud.cwd / OUTPUT).exists()


@pytest.mark.parametrize("flag", ["--job", "--rollout"])
def test_a_rollout_still_running_downloads_nothing(
    flag: str, platform: FakeServices, hud: Hud
) -> None:
    running = rollout(FIRST_TRACE, "running", "2026-12-15T10:05:00Z")
    platform.route("api", "GET", f"/v2/jobs/{JOB_ID}/traces", json=page([running]))
    platform.route("api", "GET", f"/v2/trace/{FIRST_TRACE}/info", json=running)

    result = hud(
        "download", flag, JOB_ID if flag == "--job" else FIRST_TRACE, "-o", OUTPUT, "--json"
    )

    assert (result.exit_code, result.json["error"]) == (1, "conflict"), result
    assert platform.requests("api", "POST", "/v2/trace/archives") == []
    assert not (hud.cwd / OUTPUT).exists()


@pytest.mark.parametrize(
    "task_archive",
    [
        tarball(TASK_FILES, link="environment/passwd"),
        tarball({**TASK_FILES, "../escape.sh": (b"exit 1\n", 0o755)}),
    ],
    ids=["symlink", "parent-path"],
)
def test_a_task_archive_with_an_unsafe_entry_writes_no_zip(
    task_archive: bytes, platform: FakeServices, hud: Hud
) -> None:
    platform.route(
        "api",
        "GET",
        f"/v2/tasks/{HELLO_ID}/archive",
        json=grant(platform, "unsafe.tar.gz", task_archive),
    )

    result = hud("download", TASKSET_ID, "-o", OUTPUT, "--json")

    assert (result.exit_code, result.json["error"]) == (1, "failure"), result
    assert "unsafe.tar.gz" in result.json["message"]
    assert not (hud.cwd / OUTPUT).exists()


def test_an_existing_output_is_not_overwritten(platform: FakeServices, hud: Hud) -> None:
    (hud.cwd / OUTPUT).write_bytes(b"keep")

    result = hud("download", TASKSET_ID, "-o", OUTPUT, "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert (hud.cwd / OUTPUT).read_bytes() == b"keep"
    assert platform.requests("api", "GET", "/v2/tasks/{id}/archive") == []
