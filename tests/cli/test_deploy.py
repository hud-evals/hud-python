from __future__ import annotations

import io
import json
import tarfile
from typing import TYPE_CHECKING, Any

import pytest

from tests.conftest import write_files

if TYPE_CHECKING:
    from pathlib import Path

    from starlette.websockets import WebSocket

    from tests.conftest import Hud, HudEnv
    from tests.fixtures.services import FakeServices

ENV_PY = 'from hud import Environment\nenv = Environment("example")\n'
BUILD_ID = "build-1"
ENV_ID = "bbbbbbbb-0000-4000-8000-000000000042"
PROJECT_ID = "aaaaaaaa-0000-4000-8000-000000000002"
SUCCEEDED = {
    "status": "SUCCEEDED",
    "version": "1",
    "uri": "registry.hud.test/env:1",
    "manifest": {"tasks": [], "capabilities": []},
}
LOG = [
    {"type": "log", "message": "Step 1/2 : FROM python:3.12\n", "timestamp": 0},
    {"type": "status_update", "status": "SUCCEEDED"},
    {"type": "complete", "message": "Build SUCCEEDED"},
]


def streaming(frames: list[dict[str, Any]]) -> Any:

    async def handler(websocket: WebSocket, params: dict[str, str]) -> None:
        await websocket.accept()
        for frame in frames:
            await websocket.send_text(json.dumps(frame))
        await websocket.close()

    return handler


@pytest.fixture
def builds(signed_in: FakeServices, hud: Hud) -> FakeServices:
    write_files(hud.cwd, {"env.py": ENV_PY, "Dockerfile.hud": "FROM python:3.12\n"})
    upload = f"{signed_in.url('api')}/uploads/{BUILD_ID}"
    signed_in.route(
        "api", "POST", "/v2/builds/upload-url", json={"upload_url": upload, "build_id": BUILD_ID}
    )
    signed_in.route("api", "PUT", "/uploads/{id}", json={})
    signed_in.route(
        "api", "POST", "/v2/builds/trigger", json={"id": BUILD_ID, "registry_id": ENV_ID}
    )
    signed_in.route("api", "GET", f"/v2/builds/{BUILD_ID}/status", json=SUCCEEDED)
    signed_in.websocket("api", "/v2/builds/{id}/logs", streaming(LOG))
    return signed_in


def uploaded(services: FakeServices) -> set[str]:
    (upload,) = services.requests("api", "PUT", "/uploads/{id}")
    with tarfile.open(fileobj=io.BytesIO(upload.body), mode="r:gz") as archive:
        return set(archive.getnames())


def triggered(services: FakeServices) -> dict[str, Any]:
    (trigger,) = services.bodies("api", "POST", "/v2/builds/trigger")
    return trigger


def test_env_files_build_args_and_secrets_ride_the_trigger_and_never_the_context(
    builds: FakeServices, hud: Hud
) -> None:
    write_files(
        hud.cwd, {".env": "SECRET=dotenv\n", "token.txt": "file-secret", "vars.env": "KEY=v\n"}
    )

    result = hud(
        *("deploy", "--env-file", "vars.env", "--build-arg", "PYTHON=3.12"),
        *("--secret", "id=GITHUB_TOKEN,env=GITHUB_TOKEN"),
        *("--secret", "id=FILE_TOKEN,src=token.txt"),
        *("--yes", "--json"),
        env={"GITHUB_TOKEN": "env-secret"},
    )

    assert result.exit_code == 0, result
    trigger = triggered(builds)
    assert (trigger["name"], trigger["build_id"]) == ("example", BUILD_ID)
    assert (trigger["environment_variables"], trigger["build_args"], trigger["build_secrets"]) == (
        {"KEY": "v"},
        {"PYTHON": "3.12"},
        {"GITHUB_TOKEN": "env-secret", "FILE_TOKEN": "file-secret"},
    )
    assert ".env" not in uploaded(builds)


def test_a_redeploy_keeps_the_registrys_variables_unless_given_new_ones(
    builds: FakeServices, hud: Hud
) -> None:
    write_files(hud.cwd, {".env": "SECRET=dotenv\n"})

    first = hud("deploy", "--env-file", ".env", "--yes", "--json")
    second = hud("deploy", "--yes", "--json")

    assert (first.exit_code, second.exit_code) == (0, 0), second
    assert [
        "environment_variables" in body
        for body in builds.bodies("api", "POST", "/v2/builds/trigger")
    ] == [
        True,
        False,
    ]


def test_a_deployed_compose_project_is_uploaded_whole_and_named_by_its_file(
    builds: FakeServices, hud: Hud
) -> None:
    write_files(
        hud.cwd,
        {
            "app/compose.yaml": "services:\n  main:\n    image: app:${TAG}\n",
            "app/.env": "TAG=2\n",
            "runtime.json": json.dumps({"compose": {"root": ".", "file": "app/compose.yaml"}}),
        },
    )

    result = hud("deploy", "--no-env", "--runtime-config", "runtime.json", "--yes", "--json")

    assert result.exit_code == 0, result
    sent = triggered(builds)["runtime_config"]["compose"]
    assert sent == {"file": "app/compose.yaml", "service_access": False}
    assert "app/compose.yaml" in uploaded(builds)


@pytest.mark.parametrize(
    ("root", "ignored", "reason"),
    [
        (".", "compose.yaml\n", "no Compose file 'compose.yaml'"),
        ("other", "", "this deploy uploads"),
    ],
    ids=["ignored-by-the-upload", "outside-the-upload"],
)
def test_deploy_refuses_a_compose_project_its_upload_does_not_hold(
    root: str, ignored: str, reason: str, builds: FakeServices, hud: Hud
) -> None:
    project = "services:\n  main:\n    image: app\n"
    write_files(
        hud.cwd,
        {
            "compose.yaml": project,
            "other/compose.yaml": project,
            ".dockerignore": ignored,
            "runtime.json": json.dumps({"compose": {"root": root}}),
        },
    )

    result = hud("deploy", "--no-env", "--runtime-config", "runtime.json", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert reason in result.json["message"]
    assert builds.bodies("api", "POST", "/v2/builds/trigger") == []


def test_the_build_context_follows_dockerignore_and_never_holds_secrets(
    builds: FakeServices, hud: Hud
) -> None:
    write_files(
        hud.cwd,
        {
            "nested/.env.prod": "SECRET=1",
            ".git/config": "",
            "build/out.o": "",
            "src/build/out.o": "",
            "docs/notes.md": "",
            "app/docs/notes.md": "",
            "app/__pycache__/m.pyc": "",
            "keep.pyc": "",
            "drop.pyc": "",
            ".dockerignore": "*.pyc\n!keep.pyc\n/build\ndocs\n!nested/.env.prod\n!.git\n",
        },
    )

    result = hud("deploy", "--no-env", "--yes", "--json")

    assert result.exit_code == 0, result
    sent = uploaded(builds)
    dropped = {"drop.pyc", "build/out.o", "docs/notes.md", "app/__pycache__/m.pyc"}
    assert {"keep.pyc", "src/build/out.o", "app/docs/notes.md"} <= sent
    assert not (dropped | {".git/config", "nested/.env.prod"}) & sent


@pytest.mark.parametrize(
    ("status", "frames", "exit_code", "logged"),
    [
        (SUCCEEDED, LOG, 0, "Step 1/2 : FROM python:3.12"),
        (
            {"status": "FAILED", "error_message": "pip install failed"},
            [{"type": "error", "error": "Step 2 failed"}],
            1,
            "Step 2 failed",
        ),
    ],
    ids=["a-build-that-succeeds-streams-its-log", "a-build-that-fails"],
)
def test_the_build_decides_the_exit_and_no_context_is_left_behind(
    status: dict[str, Any],
    frames: list[dict[str, Any]],
    exit_code: int,
    logged: str,
    builds: FakeServices,
    hud_env: HudEnv,
    hud: Hud,
    tmp_path: Path,
) -> None:
    (tmp_path / "tmp").mkdir()
    hud_env.set(TMPDIR=str(tmp_path / "tmp"))
    builds.route("api", "GET", f"/v2/builds/{BUILD_ID}/status", json=status)
    builds.websocket("api", "/v2/builds/{id}/logs", streaming(frames))

    result = hud("deploy", "--no-env", "--yes", "--json")

    assert (result.exit_code, result.json["success"]) == (exit_code, exit_code == 0), result
    assert logged in result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []


@pytest.mark.parametrize(
    "files",
    [{}, {"a.py": 'a = Environment("a")\n', "b.py": 'b = Environment("b")\n'}],
    ids=["no-environment-declared", "several-environments-and-no-name"],
)
def test_a_deploy_that_cannot_tell_what_to_build_is_a_usage_error(
    files: dict[str, str], signed_in: FakeServices, hud: Hud
) -> None:
    write_files(hud.cwd, files)

    result = hud("deploy", "--yes", "--json")

    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert signed_in.requests("api", "POST") == []
