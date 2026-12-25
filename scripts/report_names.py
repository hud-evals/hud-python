from __future__ import annotations

import ast
import subprocess
import sys
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout  # noqa: S603, S607


def assigned(target: ast.expr) -> set[str]:
    return {
        node.id
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def names(nodes: Iterable[ast.AST], owner: str = "") -> set[str]:
    found: set[str] = set()
    for node in nodes:
        own: set[str] = set()
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                own = {name}
            case ast.ClassDef(name=name, body=body):
                own = {name}
                found |= names(body, f"{owner}{name}.")
            case ast.Assign(targets=targets):
                own = {name for target in targets for name in assigned(target)}
            case ast.AnnAssign(target=target) | ast.TypeAlias(name=target):
                own = assigned(target)
            case ast.If() | ast.Try() | ast.ExceptHandler() | ast.With() | ast.For() | ast.While():
                found |= names(ast.iter_child_nodes(node), owner)
        found |= {f"{owner}{name}" for name in own if not name.endswith("__")}
    return found


def names_in(path: str, source: str) -> set[tuple[str, str]]:
    return {(path, name) for name in names(ast.parse(source).body)}


def listed(title: str, found: set[tuple[str, str]]) -> str:
    lines = [
        f"- `{path}`: " + ", ".join(f"`{name}`" for _, name in group)
        for path, group in groupby(sorted(found), key=itemgetter(0))
    ]
    return "\n".join([f"\n**{title}: {len(found)}**\n", *lines, ""])


def main() -> None:
    base = git("merge-base", "HEAD", sys.argv[1]).strip()
    touched = git("diff", "--name-only", "--no-renames", base, "--", "hud/*.py").splitlines()
    before: set[tuple[str, str]] = set()
    after: set[tuple[str, str]] = set()
    for path in touched:
        if git("ls-tree", "--name-only", base, "--", path):
            before |= names_in(path, git("show", f"{base}:{path}"))
        if (source := Path(path)).is_file():
            after |= names_in(path, source.read_text("utf-8"))
    sys.stdout.write(
        f"### Names in hud/\n\n{len(touched)} files touched: "
        f"{len(before)} names before, {len(after)} after.\n"
        + listed("Added", after - before)
        + listed("Removed", before - after)
    )


if __name__ == "__main__":
    main()
