from __future__ import annotations

import posixpath
import re
import tarfile
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from hud.cli import CliError

if TYPE_CHECKING:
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


@dataclass(frozen=True)
class _Rule:
    matcher: re.Pattern[str]
    include: bool
    prefix: str


def _character_class(pattern: str, i: int) -> tuple[str, int]:
    out = ["["]
    if pattern.startswith("^", i):
        out.append("^")
        i += 1
    start = i
    while i < len(pattern) and pattern[i] != "]":
        if pattern[i] == "\\":
            i += 1
            if i == len(pattern):
                raise ValueError("trailing escape in character class")
            out.append(re.escape(pattern[i]))
        elif pattern[i] == "-":
            if i == start or pattern.startswith("]", i + 1):
                raise ValueError("incomplete character range")
            out.append("-")
        else:
            out.append(re.escape(pattern[i]))
        i += 1
    if i == len(pattern) or i == start:
        raise ValueError("empty or unclosed character class")
    out.append("]")
    return "".join(out), i + 1


def _compile(pattern: str) -> re.Pattern[str]:
    if (
        pattern.startswith("**")
        and not pattern.startswith("**/")
        and not re.search(r"[*?\[\\]", pattern[2:])
    ):
        return re.compile(".*" + re.escape(pattern[2:]), re.DOTALL)
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        i += 1
        if char == "*" and pattern.startswith("*", i):
            i += 1
            if pattern.startswith("/", i):
                i += 1
            out.append(".*" if i == len(pattern) else "(?:.*/)?")
        elif char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            group, i = _character_class(pattern, i)
            out.append(group)
        elif char == "\\":
            if i == len(pattern):
                raise ValueError("trailing escape")
            out.append(re.escape(pattern[i]))
            i += 1
        else:
            out.append(re.escape(char))
    return re.compile("".join(out), re.DOTALL)


def _rules(ignore: Path) -> list[_Rule]:
    rules = [_Rule(_compile(f"**/{name}"), False, "") for name in DEFAULT_EXCLUDES]
    if not ignore.is_file():
        return rules
    for number, line in enumerate(ignore.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.startswith("#") or not line.strip():
            continue
        body = line.strip()
        include = body.startswith("!")
        pattern = posixpath.normpath(body.removeprefix("!").strip()).lstrip("/")
        try:
            if body == "!":
                raise ValueError("missing pattern after !")
            if pattern in {"", "."}:
                continue
            matcher = _compile(pattern)
        except (ValueError, re.error) as exc:
            raise CliError(
                "usage",
                f"{ignore.name}:{number}: invalid pattern {line!r}: {exc}",
                suggestion="Correct the ignore pattern and run hud deploy again.",
            ) from exc
        prefix = re.split(r"[*?\[\\]", pattern, maxsplit=1)[0]
        rules.append(_Rule(matcher, include, prefix))
    return rules


def write_build_context(root: Path, destination: Path) -> None:
    dockerfile = "Dockerfile.hud" if (root / "Dockerfile.hud").is_file() else "Dockerfile"
    ignore = root / f"{dockerfile}.dockerignore"
    if not ignore.is_file():
        ignore = root / ".dockerignore"
    rules = _rules(ignore)

    def add(directory: Path, inherited: int) -> None:
        for child in sorted(directory.iterdir()):
            if any(fnmatchcase(child.name, name) for name in SENSITIVE_EXCLUDES):
                continue
            path = child.relative_to(root).as_posix()
            match = next(
                (
                    i
                    for i in range(len(rules) - 1, inherited, -1)
                    if rules[i].matcher.fullmatch(path)
                ),
                inherited,
            )
            included = match == -1 or rules[match].include
            if included or path in {dockerfile, ignore.name}:
                archive.add(child, arcname=path, recursive=False)
            if child.is_symlink() or not child.is_dir():
                continue
            if included or any(
                rule.include
                and (rule.prefix.startswith(path + "/") or path.startswith(rule.prefix))
                for rule in rules[match + 1 :]
            ):
                add(child, match)

    with tarfile.open(destination, "w:gz") as archive:
        add(root, -1)
