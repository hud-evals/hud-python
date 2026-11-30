"""A served workspace's ``filetracking`` observation, read with ``observe`` on a session:
what a workspace with ``track_files=True`` reports about its files, what it tracks, the
deliverables it captures, and what never leaves the workspace."""

from __future__ import annotations

import base64
import hashlib
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from hud import Environment
from tests.conftest import write_files
from tests.environment.conftest import wire
from tests.serving import serving

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from tests.environment.conftest import Wire

# Larger than the per-file capture limit (5 MiB).
BIG_PDF = 5 * 1024 * 1024 + 1


def tracked(root: Path) -> Environment:
    env = Environment("tracked")
    env.workspace(root, track_files=True)
    return env


@asynccontextmanager
async def tracking(url: str) -> AsyncGenerator[Wire]:
    """A session on the served workspace, whose ``observe`` reports its file tracking."""
    async with wire(url) as peer:
        hello = await peer.call("hello")
        assert "result" in hello, hello
        yield peer


async def observe(files: Wire, *, final: bool = False) -> dict[str, Any]:
    """The ``filetracking`` records one ``observe`` returns, by record name: the first
    call's baseline, later calls' changes, and the ``final`` call's changes and capture."""
    reply = await files.call("observe", {"final": final})
    return {
        record["name"].removeprefix("filetracking."): record["payload"]
        for record in reply["result"]["records"]
    }


async def test_a_snapshot_lists_the_files_it_tracks_leaving_out_what_is_not_the_work(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    write_files(
        root,
        {
            "a.txt": "line1\n",
            "pkg/data.txt": "package data\n",
            "pkg/.gitignore": "data.txt\n",
            ".gitignore": "ignored.txt\n",
            "ignored.txt": "ignored\n",
            "node_modules/dep.js": "module.exports = 1;\n",
            ".tmp/go-build123/_pkg_.a": "compiled\n",
            ".git/config": "[core]\n",
            ".gitmodules": "[submodule]\n",
            ".env": "API_KEY=secret\n",
        },
    )

    env = tracked(root)
    async with (
        serving(env) as runtime,
        tracking(runtime.url) as files,
    ):
        snapshot = (await observe(files))["snapshot"]

    files = {entry["path"]: entry["content_hash"] for entry in snapshot["files"]}
    assert sorted(files) == [".gitignore", "a.txt", "pkg/.gitignore", "pkg/data.txt"]
    assert files["a.txt"] == hashlib.sha256(b"line1\n").hexdigest()


async def test_secrets_never_leave_in_a_diff(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_files(
        root,
        {".env": "API_KEY=supersecretvalue\n", ".gitmodules": "url = https://token@x/p.git\n"},
    )

    env = tracked(root)
    async with (
        serving(env) as runtime,
        tracking(runtime.url) as files,
    ):
        await observe(files)
        write_files(
            root,
            {
                ".env": "API_KEY=supersecretvalue\nDB_PASSWORD=hunter2\n",
                ".gitmodules": "url = https://new-token@x/p.git\n",
                ".git/config": "url = https://new-token@x/repo.git\n",
            },
        )
        edited = (await observe(files))["diff"]

    assert {patch["path"] for patch in edited["patches"]} == {".env", ".gitmodules"}
    for secret in ("supersecretvalue", "hunter2", "new-token"):
        assert secret not in str(edited)


async def test_a_flush_diffs_the_deliverables_and_captures_the_documents_under_the_limit(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    write_files(root, {".env.xlsx": "API_KEY=before"})

    env = tracked(root)
    async with (
        serving(env) as runtime,
        tracking(runtime.url) as files,
    ):
        await observe(files)
        write_files(
            root,
            {
                "analysis.py": "print('tracked by diff')\n",
                "deliverable.xlsx": "workbook bytes",
                "report.html": "<html><body>report</body></html>\n",
                ".env.xlsx": "API_KEY=after",
                "large.pdf": "%" * BIG_PDF,
            },
        )
        flushed = await observe(files, final=True)

    assert {p["path"]: p["status"] for p in flushed["diff"]["patches"]} == {
        "analysis.py": "added",
        "deliverable.xlsx": "added",
        "report.html": "added",
        ".env.xlsx": "modified",
        "large.pdf": "added",
    }
    capture = flushed["capture"]
    captured = {f["path"]: base64.b64decode(f["file"]["data"]) for f in capture["files"]}
    assert captured == {
        "deliverable.xlsx": b"workbook bytes",
        "report.html": b"<html><body>report</body></html>\n",
    }
    assert (capture["files_skipped"], capture["truncated"]) == (1, True)
    assert "API_KEY=after" not in str(flushed)
