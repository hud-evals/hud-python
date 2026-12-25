from __future__ import annotations

import ast
import sys
from pathlib import Path


def base_names(node: ast.ClassDef) -> set[str]:
    bases = [base.value if isinstance(base, ast.Subscript) else base for base in node.bases]
    return {ast.unparse(base).rpartition(".")[2] for base in bases}


def methods(node: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        member.name: member
        for member in node.body
        if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def signatures(node: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for base in base_names(node) & classes.keys():
        found |= signatures(classes[base], classes)
    for name, method in methods(node).items():
        args = method.args
        found[name] = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    return found


def ancestors(node: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> set[str]:
    direct = base_names(node)
    return direct.union(*(ancestors(classes[base], classes) for base in direct & classes.keys()))


def is_abstract(node: ast.ClassDef) -> bool:
    return any(
        ast.unparse(decorator).endswith("abstractmethod")
        for method in methods(node).values()
        for decorator in method.decorator_list
    )


def main() -> None:
    classes: dict[str, ast.ClassDef] = {}
    exported: set[str] = set()
    where: dict[str, str] = {}
    for path in sorted(Path("hud").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.ClassDef):
                classes[node.name] = node
                where[node.name] = f"{path}:{node.lineno}"
            elif (
                path.name == "__init__.py"
                and isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "__all__"
            ):
                exported |= set(ast.literal_eval(node.value))

    problems: list[str] = []
    for name, node in classes.items():
        structural = "Protocol" in base_names(node)
        if name in exported or not (structural or is_abstract(node)):
            continue
        if structural and methods(node).keys() == {"__call__"}:
            continue
        wanted = signatures(node, classes).items()
        implementations = [
            other
            for other, candidate in classes.items()
            if other != name
            and "Protocol" not in base_names(candidate)
            and not is_abstract(candidate)
            and (
                name in ancestors(candidate, classes)
                or (structural and wanted <= signatures(candidate, classes).items())
            )
        ]
        if len(implementations) == 1:
            problems.append(f"{where[name]}: {name} has one implementation, {implementations[0]}")
    if problems:
        sys.exit(
            "\n".join(problems)
            + "\nUse the implementation directly, or export an interface that users implement "
            "from its package."
        )


if __name__ == "__main__":
    main()
