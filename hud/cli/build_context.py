from __future__ import annotations

import os
import posixpath
import re
import tarfile
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property
from typing import TYPE_CHECKING, Literal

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
_WHITESPACE = "\t\n\v\f\r \x85\xa0\u1680\u2028\u2029\u202f\u205f\u3000" + "".join(
    map(chr, range(0x2000, 0x200B))
)
_REGEX_SPECIALS = frozenset(".+()|{}$")
_WILDCARDS = frozenset("*[]?^")


@dataclass(frozen=True)
class _Pattern:
    text: str
    exception: bool
    kind: Literal["exact", "prefix", "suffix", "regexp"]
    regexp: str
    origin: str

    @cached_property
    def compiled(self) -> re.Pattern[str]:
        def octal(match: re.Match[str]) -> str:
            digits = match[1]
            if digits is None:
                return match[0]
            if len(digits) == 1 and digits != "0":
                raise ValueError(f"invalid numeric escape \\{digits}")
            return re.escape(chr(int(digits, 8)))

        try:
            expression = re.sub(r"\\\\|\\([0-7]{1,3}|[89])", octal, self.regexp)
            return re.compile(expression, re.ASCII)
        except (ValueError, re.error) as exc:
            raise _invalid_pattern(self.origin, exc) from exc

    def matches(self, path: str) -> bool:
        if self.kind == "exact":
            return path == self.text
        if self.kind == "prefix":
            return path.startswith(self.text[:-2])
        if self.kind == "suffix":
            suffix = self.text[2:]
            return path.endswith(suffix) or (suffix.startswith("/") and path == suffix[1:])
        return self.compiled.match(path) is not None


@dataclass(frozen=True)
class _Matcher:
    patterns: tuple[_Pattern, ...]

    def check(
        self, path: str, is_dir: bool, parent: tuple[bool, ...]
    ) -> tuple[bool, bool, tuple[bool, ...]]:
        ignored = False
        hits: list[bool] = []
        for pattern, parent_hit in zip(self.patterns, parent, strict=True):
            hit = parent_hit
            if not hit and pattern.exception == ignored:
                hit = pattern.matches(path)
            hits.append(hit)
            if hit:
                ignored = not pattern.exception
        return ignored, not ignored or (is_dir and self._may_restore_below(path)), tuple(hits)

    def _may_restore_below(self, directory: str) -> bool:
        exceptions = [pattern.text for pattern in self.patterns if pattern.exception]
        if any(_WILDCARDS.intersection(_without_trailing_glob(text)) for text in exceptions):
            return True
        return any(
            f"{_without_trailing_glob(text)}/".startswith(f"{directory}/") for text in exceptions
        )


def _without_trailing_glob(text: str) -> str:
    return text.removesuffix("/**").removesuffix("/*")


def _clean(text: str) -> str:
    cleaned = posixpath.normpath(text.replace(os.sep, "/"))
    return cleaned[1:] if cleaned.startswith("//") else cleaned


def _invalid_pattern(origin: str, reason: object) -> CliError:
    return CliError(
        "usage",
        f"{origin}: {reason}",
        suggestion="Correct the ignore pattern and run hud deploy again.",
    )


def _class_bound(chunk: str) -> tuple[str, str]:
    if not chunk or chunk[0] in "-]":
        raise ValueError("bad character class")
    if chunk[0] == "\\":
        chunk = chunk[1:]
        if not chunk:
            raise ValueError("bad character class")
    if len(chunk) == 1:
        raise ValueError("unclosed character class")
    return chunk[0], chunk[1:]


def _match_chunk(chunk: str, name: str) -> str | None:
    failed = False
    while chunk:
        failed = failed or not name
        char = chunk[0]
        if char == "[":
            current = "\0" if failed else name[0]
            name = name if failed else name[1:]
            chunk = chunk[1:]
            negated = chunk.startswith("^")
            chunk = chunk.removeprefix("^")
            matched = False
            ranges = 0
            while not (ranges and chunk.startswith("]")):
                low, chunk = _class_bound(chunk)
                high = low
                if chunk[0] == "-":
                    high, chunk = _class_bound(chunk[1:])
                matched = matched or low <= current <= high
                ranges += 1
            chunk = chunk[1:]
            failed = failed or matched == negated
            continue
        if char == "\\":
            chunk = chunk[1:]
            if not chunk:
                raise ValueError("trailing escape")
        if not failed:
            failed = (name[0] == "/") if char == "?" else (chunk[0] != name[0])
            name = name[1:]
        chunk = chunk[1:]
    return None if failed else name


def _scan_chunk(pattern: str) -> tuple[bool, str, str]:
    rest = pattern.lstrip("*")
    star = len(rest) != len(pattern)
    in_class = False
    i = 0
    while i < len(rest):
        char = rest[i]
        if char == "\\" and i + 1 < len(rest):
            i += 1
        elif char in "[]":
            in_class = char == "["
        elif char == "*" and not in_class:
            return star, rest[:i], rest[i:]
        i += 1
    return star, rest, ""


def _check_syntax(pattern: str) -> None:
    name = "."
    while pattern:
        star, chunk, pattern = _scan_chunk(pattern)
        if star and not chunk:
            return
        rest = _match_chunk(chunk, name)
        if rest is not None and (not rest or pattern):
            name = rest
            continue
        if not star:
            return
        for i in range(len(name)):
            if name[i] == "/":
                return
            rest = _match_chunk(chunk, name[i + 1 :])
            if rest is not None and (pattern or not rest):
                name = rest
                break
        else:
            return


def _compile(text: str, exception: bool, origin: str) -> _Pattern:
    _check_syntax(text)
    regexp = ["^"]
    kind: Literal["exact", "prefix", "suffix", "regexp"] = "exact"
    i = 0
    while i < len(text):
        start = i
        char = text[i]
        i += 1
        if char == "*" and text.startswith("*", i):
            i += 1
            if text.startswith("/", i):
                i += 1
            if i < len(text):
                regexp.append("(.*/)?")
                kind = "regexp"
            elif kind == "exact":
                kind = "prefix"
            else:
                regexp.append(".*")
                kind = "regexp"
            if start == 0:
                kind = "suffix"
        elif char == "*":
            regexp.append("[^/]*")
            kind = "regexp"
        elif char == "?":
            regexp.append("[^/]")
            kind = "regexp"
        elif char in _REGEX_SPECIALS:
            regexp.append("\\" + char)
        elif char == "\\" and i < len(text):
            regexp.append("\\" + text[i])
            i += 1
            kind = "regexp"
        elif char == "\\":
            regexp.append("\\")
        elif char in "[]":
            regexp.append(char)
            kind = "regexp"
        else:
            regexp.append(char)
    anchor = "$" if regexp[-1] == "\\" else r"\Z"
    return _Pattern(text, exception, kind, "".join(regexp) + anchor, origin)


def _read_ignore_file(ignore: Path) -> list[_Pattern]:
    patterns: list[_Pattern] = []
    if not ignore.is_file():
        return patterns
    try:
        lines = ignore.read_text(encoding="utf-8-sig").split("\n")
    except UnicodeDecodeError as exc:
        raise CliError(
            "usage",
            f"{ignore.name} is not valid UTF-8 at byte {exc.start}.",
            suggestion="Save the ignore file as UTF-8 and run hud deploy again.",
        ) from exc
    for number, line in enumerate(lines, 1):
        if line.startswith("#"):
            continue
        body = line.strip(_WHITESPACE)
        if not body:
            continue
        exception = body.startswith("!")
        text = body.removeprefix("!").strip(_WHITESPACE)
        if text:
            text = _clean(text)
            if len(text) > 1 and text.startswith("/"):
                text = text[1:]
        text = _clean(("!" if exception else "") + text)
        origin = f"{ignore.name}:{number}: invalid pattern {line!r}"
        try:
            if text == "!":
                raise ValueError("missing pattern after !")
            patterns.append(_compile(text.removeprefix("!"), exception, origin))
        except ValueError as exc:
            raise _invalid_pattern(origin, exc) from exc
    return patterns


def write_build_context(root: Path, destination: Path) -> None:
    dockerfile = "Dockerfile.hud" if (root / "Dockerfile.hud").is_file() else "Dockerfile"
    ignore = root / f"{dockerfile}.dockerignore"
    if not ignore.is_file():
        ignore = root / ".dockerignore"
    user_patterns = tuple(_read_ignore_file(ignore))
    defaults = tuple(_compile(f"**/{name}", False, name) for name in DEFAULT_EXCLUDES)
    matchers = (_Matcher(user_patterns), _Matcher(defaults + user_patterns))
    always_sent = {dockerfile, ignore.name}
    pending: list[Path] = []

    def add(directory: Path, parents: tuple[tuple[bool, ...], ...]) -> None:
        for child in sorted(directory.iterdir()):
            if any(fnmatchcase(child.name, name) for name in SENSITIVE_EXCLUDES):
                continue
            path = child.relative_to(root).as_posix()
            is_dir = child.is_dir() and not child.is_symlink()
            results = [
                matcher.check(path, is_dir, parent)
                for matcher, parent in zip(matchers, parents, strict=True)
            ]
            if not any(ignored for ignored, _, _ in results) or path in always_sent:
                for parent_dir in pending:
                    archive.add(
                        parent_dir, arcname=parent_dir.relative_to(root).as_posix(), recursive=False
                    )
                pending.clear()
                archive.add(child, arcname=path, recursive=False)
            elif is_dir:
                pending.append(child)
            if is_dir and all(walk for _, walk, _ in results):
                add(child, tuple(hits for _, _, hits in results))
            if pending and pending[-1] == child:
                pending.pop()

    with tarfile.open(destination, "w:gz") as archive:
        add(root, tuple((False,) * len(matcher.patterns) for matcher in matchers))
