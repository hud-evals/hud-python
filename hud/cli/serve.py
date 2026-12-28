from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.text import Text

from hud.cli import console
from hud.command import key_values
from hud.environment.env import load_environment
from hud.environment.server import serve
from hud.environment.wire import CONTROL_PORT
from hud.utils.process import run_until_terminated

SERVE_HELP = """Serve an Environment's control channel locally over TCP.

[not dim]Examples:
    hud serve                # the environment in env.py
    hud serve env.py:judge   # one of several in a file
    hud serve env.py -p 9000 # serve on a specific port
    hud serve pkg.mod:make_env --arg name=demo  # call a factory[/not dim]"""


def serve_command(
    target: str = typer.Argument(
        "env.py",
        help="The environment: file.py, file.py:name, or module:attribute (may be a factory).",
    ),
    port: int = typer.Option(
        CONTROL_PORT, "--port", "-p", help="Port to serve the environment control channel on."
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Interface to bind (use 0.0.0.0 inside containers)."
    ),
    arg: list[str] | None = typer.Option(
        None, "--arg", help="An argument of the factory, as key=value (repeatable)."
    ),
    *,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show detailed logs.")] = False,
) -> None:
    if verbose:
        logging.basicConfig(level=logging.INFO)

    sys.path.insert(0, str(Path.cwd()))
    env = load_environment(target, dict(key_values(arg or [], label="--arg")))

    console.section_title("Environment")
    for line in (
        env.name,
        f"serving on tcp://{host}:{port}",
        f"{len(env.tasks)} task(s), {len(env.capabilities)} capability(ies)",
    ):
        console.stderr.print(Text.assemble(("•", console.GOLD), f" {line}"))
    console.hint("Press Ctrl+C to stop.")
    try:
        run_until_terminated(serve(env, host, port))
    except KeyboardInterrupt:
        console.info("Stopped.")
