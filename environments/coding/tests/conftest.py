import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hud.environment import Workspace

SANDBOXED = (
    sys.platform == "linux"
    and os.geteuid() == 0
    and shutil.which("bwrap") is not None
    and Path(sys.prefix).is_relative_to("/usr")
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if SANDBOXED:
        return
    skip = pytest.mark.skip(reason="needs Linux, root, bubblewrap, and the environment under /usr")
    for item in items:
        if "sandbox" in item.keywords:
            item.add_marker(skip)


def git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", f"safe.directory={cwd}", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="session")
def fixture_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    repo = tmp_path_factory.mktemp("fixture-repo")
    (repo / "widget.py").write_text("BROKEN = True\n")
    for args in (
        ("init", "-q", "-b", "main"),
        ("add", "-A"),
        ("commit", "-qm", "buggy widget"),
        ("branch", "bug_baseline"),
        ("checkout", "-qb", "bug_golden"),
    ):
        git(repo, *args).check_returncode()
    (repo / "widget.py").write_text("BROKEN = False\n")
    git(repo, "commit", "-qam", "reference fix").check_returncode()
    return repo


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fixture_repo: Path) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HUD_TELEMETRY_ENABLED", "0")
    monkeypatch.setenv("REPO_URL", str(fixture_repo))
    monkeypatch.setenv("REPO_DIR", str(tmp_path / "repo"))
    monkeypatch.setenv("BASELINE_DIR", str(tmp_path / "baseline"))
    return tmp_path / "repo"


@pytest.fixture
async def workspace(tmp_path: Path):
    root = tmp_path / "workspace"
    served = Workspace(root, guest_path=str(root), network=False, shell_uid=1000, require_isolation=True)
    await served.start()
    yield served
    await served.stop()
