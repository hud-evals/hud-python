from __future__ import annotations

import io
import json
import os
import subprocess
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
            "keep.pyc": "",
            "drop.pyc": "",
            ".dockerignore": "*.pyc\n!keep.pyc\n/build\n!nested/.env.prod\n!.git\n",
        },
    )

    result = hud("deploy", "--no-env", "--yes", "--json")

    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert {"keep.pyc", "src/build/out.o"} <= sent
    assert not {"drop.pyc", "build/out.o", ".git/config", "nested/.env.prod"} & sent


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


def test_deploy_matches_from_the_context_root(builds: FakeServices, hud: Hud) -> None:
    write_files(
        hud.cwd,
        {
            ".dockerignore": "docs\n./build/\n*.pem\n**/cache\ndata/[a-c]?.csv\n",
            "docs/internal": "",
            "app/docs/guide": "",
            "build/out": "",
            "app/build/out": "",
            "root.pem": "",
            "app/local.pem": "",
            "app/cache/file": "",
            "cache/file": "",
            "data/b1.csv": "",
            "data/z1.csv": "",
        },
    )
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert {"app/docs/guide", "app/build/out", "app/local.pem", "data/z1.csv"} <= sent
    assert (
        not {
            "docs/internal",
            "build/out",
            "root.pem",
            "app/cache/file",
            "cache/file",
            "data/b1.csv",
        }
        & sent
    )


def test_deploy_restores_nested_exceptions_without_restoring_secrets(
    builds: FakeServices, hud: Hud
) -> None:
    write_files(
        hud.cwd,
        {
            ".dockerignore": (
                "**/docs\n!app/docs/guide\n!app/docs/private\napp/docs/private\n"
                "!app/.env.prod\n!app/.git/config\n!app/.venv/keep\n"
            ),
            "app/docs/guide": "",
            "app/docs/private": "",
            "app/docs/other": "",
            "app/.git/config": "",
            "app/.env.prod": "",
            "app/.venv/keep": "",
            "app/.venv/other": "",
            "app/node_modules/lib": "",
        },
    )
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert {"app/docs", "app/docs/guide", "app/.venv/keep"} <= sent
    assert (
        not {
            "app/docs/private",
            "app/docs/other",
            "app/.git/config",
            "app/.env.prod",
            "app/.venv/other",
            "app/node_modules/lib",
        }
        & sent
    )


@pytest.mark.parametrize(
    ("ignore", "kept", "withheld"),
    [
        ("build\n!build/keep\n*\n", {"build/keep"}, {"build/drop", "other/file"}),
        ("*/x\n!lib\n", {"lib/y"}, {"lib/x", "app/x"}),
        (
            "*/credentials.json\n!node_modules\n",
            {"node_modules/lib.js"},
            {"node_modules/credentials.json"},
        ),
    ],
)
def test_deploy_resolves_exceptions_with_buildkit_precedence(
    builds: FakeServices, hud: Hud, ignore: str, kept: set[str], withheld: set[str]
) -> None:
    write_files(hud.cwd, {".dockerignore": ignore, **dict.fromkeys(kept | withheld, "")})
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert kept <= sent
    assert not withheld & sent


def test_deploy_respects_native_ignore_separators(builds: FakeServices, hud: Hud) -> None:
    write_files(
        hud.cwd,
        {
            ".dockerignore": (
                "secrets\\token.txt\n"
                "//server/share/notes\n"
                "server/share/token\n"
                "!\\\\server\\share\\token\n"
            ),
            "server/share/notes": "",
            "server/share/token": "",
            "secrets/token.txt": "",
            "secrets/keep": "",
        },
    )
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert "server/share/token" not in sent
    assert ("server/share/notes" in sent) == (os.sep == "\\")
    assert "secrets/keep" in sent
    assert ("secrets/token.txt" in sent) == (os.sep == "/")


@pytest.mark.skipif(os.sep != "/", reason="Windows treats backslashes as separators")
@pytest.mark.parametrize("pattern", [r"\61", r"[\61]", r"\d", r"[\d]"])
def test_deploy_matches_docker_numeric_escapes(
    builds: FakeServices, hud: Hud, pattern: str
) -> None:
    write_files(hud.cwd, {".dockerignore": pattern, "1": "", "d": "", "\u0661": ""})
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert "1" not in sent
    assert {"d", "\u0661"} <= sent


@pytest.mark.skipif(os.sep != "/", reason="Windows treats backslashes as separators")
@pytest.mark.parametrize("pattern", [r"[\1]", r"**/\1"])
def test_deploy_rejects_backreferences(builds: FakeServices, hud: Hud, pattern: str) -> None:
    write_files(hud.cwd, {".dockerignore": pattern})
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert not builds.requests("api", "PUT", "/uploads/{id}")


def test_deploy_uses_the_selected_dockerfiles_ignore_file(builds: FakeServices, hud: Hud) -> None:
    write_files(
        hud.cwd,
        {
            ".dockerignore": "keep\n",
            "Dockerfile.dockerignore": "keep\n",
            "Dockerfile.hud.dockerignore": "*\n!keep\n",
            "keep": "",
            "drop": "",
        },
    )
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    sent = uploaded(builds)
    assert sent == {"Dockerfile.hud", "Dockerfile.hud.dockerignore", "keep"}


def test_deploy_rejects_an_unreadable_ignore_file(builds: FakeServices, hud: Hud) -> None:
    (hud.cwd / ".dockerignore").write_bytes(b"docs\n\xff")
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert ".dockerignore" in result.json["message"]
    assert not builds.requests("api", "PUT", "/uploads/{id}")


@pytest.mark.parametrize("pattern", ["!", "private/[abc", "private/[z-a]"])
def test_bad_ignore_patterns_stop_before_upload(
    builds: FakeServices, hud: Hud, pattern: str
) -> None:
    write_files(hud.cwd, {".dockerignore": f"docs\n{pattern}\n"})
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert (result.exit_code, result.json["error"]) == (2, "usage"), result
    assert ".dockerignore:2" in result.stdout + result.stderr
    assert not builds.requests("api", "PUT", "/uploads/{id}")


@pytest.mark.docker
@pytest.mark.e2e
def test_deploy_selects_the_same_sources_as_buildkit(
    builds: FakeServices, hud: Hud, tmp_path: Path
) -> None:
    sources = {
        "docs/notes",
        "app/docs/notes",
        "app/data/a1.csv",
        "app/data/d2.csv",
        "root.pem",
        "app/secret.pem",
        "app/cache/keep",
        "app/cache/drop",
        "temp/log",
        "app/temp/log",
        "app/data/keep",
        "build/keep",
        "build/drop",
        "lib/x",
        "lib/y",
    }
    write_files(
        hud.cwd,
        {
            "Dockerfile.hud": "FROM scratch\nCOPY . /\n",
            ".dockerignore": (
                "docs\n./temp/\n**.pem\n**/cache\n!app/cache/keep\napp/data/[a-c]?.csv\n"
                "build\n!build/keep\n*/x\n!lib\n"
            ),
            **dict.fromkeys(sources, "fixture"),
        },
    )
    output = tmp_path / "export"
    subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "-f",
            "Dockerfile.hud",
            "--output",
            f"type=local,dest={output}",
            ".",
        ],
        cwd=hud.cwd,
        check=True,
    )
    result = hud("deploy", "--no-env", "--yes", "--json")
    assert result.exit_code == 0, result
    assert uploaded(builds) & sources == {path for path in sources if (output / path).is_file()}
