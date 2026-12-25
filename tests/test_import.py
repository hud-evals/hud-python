from __future__ import annotations

import subprocess
import sys

IMPORT_AS_WINDOWS = """
import socketserver
import sys

import hud

for name in [n for n in sys.modules if n == "hud" or n.startswith("hud.")]:
    del sys.modules[name]

sys.platform = "win32"
sys.modules["pty"] = None  # a Windows interpreter has no pty module to import
socketserver.__dict__.pop("ThreadingUnixStreamServer", None)  # nor this server

import hud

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
        "import sys, hud, hud.environment.__main__, hud.eval.__main__; "
        "print([m for m in ('typer', 'hud.cli') if m in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", loaded], capture_output=True, text=True, timeout=120
    )

    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr
