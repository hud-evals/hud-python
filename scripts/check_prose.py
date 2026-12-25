from __future__ import annotations

import ast
import re
import sys
import tokenize
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

DIRECTIVE = re.compile(
    r"# noqa: [A-Z]+\d+(, [A-Z]+\d+)*"
    r"|# (ty|type): ignore\[[\w-]+(, ?[\w-]+)*\]"
    r"|# pragma: no (cover|branch)"
    r"|# fmt: (on|off|skip)"
)


def comments(path: Path) -> Iterator[tuple[int, str]]:
    with path.open("rb") as source:
        for token in tokenize.tokenize(source.readline):
            if token.type != tokenize.COMMENT or DIRECTIVE.fullmatch(token.string):
                continue
            if token.start != (1, 0) or not token.string.startswith("#!"):
                yield token.start[0], f"comment: {token.string}"


def strings(node: ast.AST, *, private: bool = False) -> Iterator[tuple[int, str]]:
    documented = isinstance(
        node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    )
    for child in ast.iter_child_nodes(node):
        match child:
            case ast.Expr(value=ast.Constant(value=str(text))):
                if not documented or child is not node.body[0]:
                    yield child.lineno, "string used as a comment"
                elif isinstance(node, ast.Module):
                    yield child.lineno, "docstring on a module"
                elif private:
                    yield child.lineno, "docstring on a private name or a test"
                elif "\n" in text:
                    yield child.lineno, "docstring longer than one line"
            case (
                ast.ClassDef(name=name)
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
            ):
                hidden = name.startswith(("_", "test_", "Test"))
                yield from strings(child, private=private or hidden)
            case _:
                yield from strings(child, private=private)


def main() -> None:
    problems = [
        f"{path}:{line}: {problem}"
        for root in ("hud", "tests")
        for path in sorted(Path(root).rglob("*.py"))
        for line, problem in sorted(
            [
                *comments(path),
                *strings(ast.parse(path.read_text("utf-8"))),
            ]
        )
    ]
    if problems:
        sys.exit(
            "\n".join(problems)
            + "\nSay it with a name, a type or a test (AGENTS.md, Code), and delete the prose."
        )


if __name__ == "__main__":
    main()
