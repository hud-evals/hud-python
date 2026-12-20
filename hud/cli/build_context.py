from __future__ import annotations

import os
import tarfile
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from e2b_dockerfile_utils import PatternMatcher

from hud.cli import CliError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

SENSITIVE_EXCLUDES = (".git", ".env", ".env.*", "*.env")
DEFAULT_EXCLUDES = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".DS_Store",
    "Thumbs.db",
)


def _matchers(ignore: Path) -> tuple[PatternMatcher, PatternMatcher]:
    try:
        rules = ignore.read_text(encoding="utf-8-sig").splitlines() if ignore.is_file() else []
    except UnicodeDecodeError as exc:
        raise CliError(
            "usage",
            f"{ignore.name} is not valid UTF-8 at byte {exc.start}.",
            suggestion="Save the ignore file as UTF-8 and run hud deploy again.",
        ) from exc

    defaults = [f"**/{name}" for name in DEFAULT_EXCLUDES]
    try:
        return (
            PatternMatcher(rules, backslash_is_separator=os.sep == "\\"),
            PatternMatcher(defaults + rules, backslash_is_separator=os.sep == "\\"),
        )
    except ValueError as exc:
        raise CliError(
            "usage",
            f"{ignore.name}: {exc}",
            suggestion="Correct the ignore pattern and run hud deploy again.",
        ) from exc


def write_build_context(root: Path, destination: Path) -> None:
    dockerfile = "Dockerfile.hud" if (root / "Dockerfile.hud").is_file() else "Dockerfile"
    ignore = root / f"{dockerfile}.dockerignore"
    if not ignore.is_file():
        ignore = root / ".dockerignore"
    matchers = _matchers(ignore)
    always_sent = {dockerfile, ignore.name}

    def entries(directory: Path) -> Iterator[Path]:
        for child in sorted(directory.iterdir()):
            if any(fnmatchcase(child.name, name) for name in SENSITIVE_EXCLUDES):
                continue
            path = child.relative_to(root).as_posix()
            excluded_by = [matcher for matcher in matchers if matcher.matches(path)]
            included = not excluded_by or path in always_sent
            if included:
                yield child
            if child.is_symlink() or not child.is_dir():
                continue
            if any(not matcher.may_match_under(path) for matcher in excluded_by):
                continue
            descendants = entries(child)
            if not included:
                first = next(descendants, None)
                if first is None:
                    continue
                yield child
                yield first
            yield from descendants

    with tarfile.open(destination, "w:gz") as archive:
        for entry in entries(root):
            archive.add(entry, arcname=entry.relative_to(root).as_posix(), recursive=False)
