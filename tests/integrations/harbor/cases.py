from __future__ import annotations

import shutil
import subprocess
import tomllib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


def read_expected(case: Path) -> dict[str, Any]:
    spec = case / "expected.toml"
    return tomllib.loads(spec.read_text("utf-8")) if spec.is_file() else {}


def assemble_case(case: Path, into: Path) -> None:
    base = read_expected(case).get("base")
    if base is not None:
        assemble_case(case.parent / base, into)
    shutil.copytree(
        case,
        into,
        symlinks=True,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("expected.toml", "__pycache__"),
    )


def build_images(folder: Path) -> dict[Path, str]:
    images = {}
    for dockerfile in (*folder.glob("environment/Dockerfile"), *folder.glob("tests/Dockerfile")):
        built = subprocess.run(
            ["docker", "build", "--quiet", str(dockerfile.parent)],
            capture_output=True,
            text=True,
            check=True,
        )
        images[dockerfile.parent] = built.stdout.strip()
    return images
