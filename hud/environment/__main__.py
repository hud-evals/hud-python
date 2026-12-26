from __future__ import annotations

import argparse

from hud.utils.arguments import key_values
from hud.utils.process import run_until_terminated

from . import load_environment
from .server import serve


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hud.environment",
        description="Serve an Environment's control channel over TCP.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default="env",
        help="An env source ('env:env', 'env', 'env.py') or a factory "
        "('pkg.mod:make_env' with --arg).",
    )
    parser.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="An argument passed to a factory target (repeatable).",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Interface to bind (0.0.0.0 inside containers)."
    )
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = ephemeral).")
    options = parser.parse_args()
    try:
        args = dict(key_values(options.arg, option="--arg"))
    except ValueError as exc:
        parser.error(str(exc))
    env = load_environment(options.target, args=args)
    run_until_terminated(serve(env, options.host, options.port))


if __name__ == "__main__":
    main()
