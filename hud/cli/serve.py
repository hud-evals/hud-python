from __future__ import annotations

import logging
from typing import Annotated

import typer
from rich.markup import escape

from hud.cli.hud_console import HUDConsole
from hud.environment import load_environment
from hud.environment.server import serve
from hud.runtimes.serve import CONTROL_PORT
from hud.utils.arguments import key_values
from hud.utils.process import run_until_terminated

hud_console = HUDConsole()


SERVE_HELP = """Serve an Environment's control channel locally over TCP.

[not dim]Examples:
    hud serve                # auto-detect env.py
    hud serve env:env        # explicit module:attribute
    hud serve env.py -p 9000 # serve on a specific port
    hud serve pkg.mod:make_env --arg name=demo  # call a factory[/not dim]"""


def serve_command(
    target: str = typer.Argument(
        "env",
        help="An env source ('env:env', 'env', 'env.py') or a factory "
        "('pkg.mod:make_env' with --arg).",
    ),
    port: int = typer.Option(
        CONTROL_PORT, "--port", "-p", help="Port to serve the environment control channel on."
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Interface to bind (use 0.0.0.0 inside containers)."
    ),
    arg: list[str] | None = typer.Option(
        None, "--arg", help="key=value passed to a factory target (repeatable)."
    ),
    *,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show detailed logs.")] = False,
) -> None:
    if verbose:
        logging.basicConfig(level=logging.INFO)

    env = load_environment(target, args=dict(key_values(arg or [], option="--arg")))

    hud_console.section_title("Environment")
    hud_console.print(f"{hud_console.sym.ITEM} {escape(env.name)}", highlight=False)
    hud_console.print(f"{hud_console.sym.ITEM} serving on tcp://{host}:{port}", highlight=False)
    hud_console.print(
        f"{hud_console.sym.ITEM} {len(env.tasks)} task(s), {len(env.capabilities)} capability(ies)",
        highlight=False,
    )
    hud_console.hint("Press Ctrl+C to stop.")
    try:
        run_until_terminated(serve(env, host, port))
    except KeyboardInterrupt:
        hud_console.info("Stopped.")
