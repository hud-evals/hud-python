from __future__ import annotations

import subprocess
import sys
from pathlib import Path

IMPORT_AS_WINDOWS = """
import socketserver
import sys

import hud
for attr in hud.__all__:
    getattr(hud, attr)

for name in [n for n in sys.modules if n == "hud" or n.startswith("hud.")]:
    del sys.modules[name]

sys.platform = "win32"
sys.modules["pty"] = None  # a Windows interpreter has no pty module to import
socketserver.__dict__.pop("ThreadingUnixStreamServer", None)  # nor this server

import hud
for attr in hud.__all__:
    getattr(hud, attr)

print("IMPORTED")
"""


def test_the_package_imports_where_unix_sockets_do_not_exist() -> None:
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_AS_WINDOWS], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    assert "IMPORTED" in result.stdout


def test_the_sdk_imports_without_the_cli() -> None:
    loaded = (
        "import sys, hud; "
        "[getattr(hud, name) for name in hud.__all__]; "
        "print([m for m in ('typer', 'hud.cli', 'hud.utils.hud_console') if m in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", loaded], capture_output=True, text=True, timeout=120
    )

    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr


def test_the_namespace_host_runs_without_loading_the_sdk() -> None:
    target = str(Path(__file__).resolve().parents[1] / "hud" / "environment" / "namespace.py")
    allowed = {
        "hud",
        "hud.environment",
        "hud.environment.streams",
        "hud.utils",
        "hud.utils.process",
    }
    script = "\n".join(
        [
            "import runpy, sys",
            f"target = {target!r}",
            "sys.argv = [target, '--help']",
            "try:",
            "    runpy.run_path(target, run_name='__main__')",
            "except SystemExit as exc:",
            "    assert exc.code == 0, exc.code",
            "loaded = sorted(m for m in sys.modules if m == 'hud' or m.startswith('hud.'))",
            f"unexpected = [m for m in loaded if m not in {sorted(allowed)!r}]",
            "print(unexpected)",
        ]
    )

    result = subprocess.run(
        [sys.executable, "-P", "-c", script], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("[]"), result.stdout
