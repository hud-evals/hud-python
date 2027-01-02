from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TextIO

import httpx2
import typer
from dotenv import dotenv_values
from packaging.version import parse as parse_version
from rich.text import Text

from hud.cli import CLI, CliError, CLISettings, Identity, console, set_env_values
from hud.cli.deploy import DEPLOY_HELP, deploy_command
from hud.cli.eval import EVAL_HELP, eval_command
from hud.cli.init import INIT_HELP, init_command
from hud.cli.jobs import jobs_app
from hud.cli.models import models_app
from hud.cli.project import project_app
from hud.cli.qa import qa_app
from hud.cli.serve import SERVE_HELP, serve_command
from hud.cli.sync import sync_app
from hud.cli.task import task_app
from hud.cli.trace import trace_app
from hud.cli.upload import UPLOAD_HELP, upload_command
from hud.command import key_values
from hud.utils.exceptions import HudDeprecationWarning
from hud.utils.platform import PlatformClient
from hud.utils.process import export_environment, inherit_environment
from hud.version import __version__

if TYPE_CHECKING:
    from collections.abc import Generator

_INSTALL_ID_KEY = "HUD_INSTALL_ID"
_FIRST_RUN_NOTICE = "hud collects anonymous CLI usage. Disable: hud set HUD_CLI_ANALYTICS_ENABLED=0"
_VERSION_CACHE = Path(".hud") / ".cache" / "version_check.json"
_VERSION_TTL_S = 6 * 60 * 60
_PYPI = "https://pypi.org/pypi/hud/json"
_BEST_EFFORT = httpx2.Timeout(1.0, connect=0.5)


app = CLI(
    name="hud",
    help="Build, test, and deploy HUD environments.",
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_enable=False,
)


def set_command(
    assignments: list[str] = typer.Argument(
        ..., help="One or more KEY=VALUE pairs to persist in ~/.hud/.env"
    ),
) -> dict[str, object]:
    updates = dict(key_values(assignments, label="hud set"))
    if unread := [name for name in updates if not name.startswith("HUD_")]:
        raise CliError(
            "usage",
            f"hud never reads {', '.join(unread)} from its saved settings, only names that start "
            "with HUD_; nothing was saved.",
            suggestion="Export the variable, or start with uv run --env-file .env.",
        )
    path = set_env_values(updates)
    console.success("Saved credentials to user config")
    console.info(f"Location: {path}")
    console.info(f"Keys: {', '.join(updates)}")
    return {"path": str(path), "keys": list(updates)}


async def whoami() -> dict[str, object]:
    async with PlatformClient() as platform:
        identity = await platform.get("/auth/me", Identity)
    console.stdout.print(
        console.key_value_table(
            {
                "API": platform.settings.api_url,
                "User": identity.email or str(identity.user_id),
                "Team": f"{identity.team_name} ({identity.team_slug})",
                "Role": identity.role,
            }
        )
    )
    return {"api_url": platform.settings.api_url, **identity.model_dump(mode="json")}


def version() -> dict[str, str]:
    result = {"name": "hud", "version": __version__}
    console.stdout.print(Text.assemble("HUD CLI version: ", (result["version"], "cyan")))
    return result


@app.callback(invoke_without_command=True)
def root_command(
    ctx: typer.Context,
    *,
    show_help: Annotated[bool, typer.Option("--help", help="Show help.")] = False,
) -> None:
    if show_help:
        typer.echo(ctx.get_help())
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(2)


def underlying_error(error: BaseException) -> BaseException | None:
    current: BaseException | None = error
    while isinstance(current, (SystemExit, typer.Exit)):
        current = current.__cause__ or current.__context__
    return current


@contextlib.contextmanager
def recorded_invocation(argv: list[str], cli: typer.Typer) -> Generator[None]:
    started = time.monotonic()
    exit_code = 0
    error_class: str | None = None
    try:
        yield
    except BaseException as error:
        if isinstance(error, SystemExit):
            exit_code = error.code if isinstance(error.code, int) else 1
        else:
            exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        underlying = underlying_error(error)
        error_class = type(underlying).__name__ if underlying is not None else None
        raise
    finally:
        with contextlib.suppress(Exception):
            if CLISettings().cli_analytics_enabled:
                words = [arg for arg in argv[1:] if not arg.startswith("-")]
                if not words:
                    tokens: tuple[str, str | None] = ("help", None)
                else:
                    registry = {
                        name: frozenset(getattr(command, "commands", {}))
                        for name, command in typer.main.get_group(cli).commands.items()
                    }
                    if words[0] not in registry:
                        tokens = ("other", None)
                    else:
                        command = words[0]
                        subcommand = (
                            words[1] if len(words) > 1 and words[1] in registry[command] else None
                        )
                        tokens = (command, subcommand)
                existing = (
                    dotenv_values(Path.home() / ".hud" / ".env", interpolate=False).get(
                        _INSTALL_ID_KEY
                    )
                    or ""
                )
                try:
                    install_id = str(uuid.UUID(existing))
                except ValueError:
                    install_id = str(uuid.uuid4())
                    set_env_values({_INSTALL_ID_KEY: install_id})
                    sys.stderr.write(_FIRST_RUN_NOTICE + "\n")
                command, subcommand = tokens
                payload = {
                    "events": [
                        {
                            "command": command,
                            "subcommand": subcommand,
                            "exit_code": exit_code,
                            "error_class": error_class,
                            "duration_ms": int((time.monotonic() - started) * 1000),
                            "cli_version": __version__,
                            "python_version": ".".join(map(str, sys.version_info[:3])),
                            "os": (
                                sys.platform
                                if sys.platform in ("linux", "darwin", "win32")
                                else "other"
                            ),
                            "is_ci": CLISettings().ci is not None,
                            "install_id": install_id,
                        }
                    ]
                }
                asyncio.run(_record_usage(payload))


async def _record_usage(payload: dict[str, Any]) -> None:
    async with PlatformClient() as platform:
        await platform.http.post(
            f"{platform.settings.telemetry_url}/sdk-events/cli", json=payload, timeout=_BEST_EFFORT
        )


async def _latest_version() -> str:
    async with PlatformClient() as platform:
        response = await platform.http.get(_PYPI, timeout=_BEST_EFFORT)
    return response.json()["info"]["version"]


def notify_if_outdated(argv: list[str]) -> None:
    cli = CLISettings()
    if cli.ci is not None or not sys.stderr.isatty():
        return
    if not any(not arg.startswith("-") for arg in argv[1:]):
        return
    with contextlib.suppress(Exception):
        cache = Path.home() / _VERSION_CACHE
        cached: dict[str, Any] = (
            json.loads(cache.read_text()) if cache.exists() else {"checked_at": 0.0}
        )
        fetched = time.time() - cached["checked_at"] > _VERSION_TTL_S
        latest = asyncio.run(_latest_version()) if fetched else cached["latest"]
        if parse_version(latest) > parse_version(__version__):
            tool_install = "uv/tools/" in sys.prefix.replace("\\", "/")
            in_project_venv = not tool_install and (
                sys.prefix != sys.base_prefix or cli.virtual_env is not None
            )
            upgrade = "uv sync --upgrade-package hud" if in_project_venv else "uv tool upgrade hud"
            sys.stderr.write(
                f"A new version of hud is available: {latest} (current: {__version__})\n"
                f"Run: {upgrade}\n"
            )
        if fetched:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"latest": latest, "checked_at": time.time()}))


def render_hud_warnings() -> None:
    """Print ``HudDeprecationWarning`` through the console; other warnings keep Python's format."""
    show_default = warnings.showwarning

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if issubclass(category, HudDeprecationWarning):
            console.warning(str(message))
        else:
            show_default(message, category, filename, lineno, file, line)

    warnings.showwarning = show  # ty: ignore[invalid-assignment]


def main() -> None:
    if sys.platform == "win32":
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "buffer"):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    for path in (Path.cwd() / ".env", Path.home() / ".hud" / ".env"):
        settings = {
            name: value
            for name, value in dotenv_values(path).items()
            if name.startswith("HUD_") and value is not None
        }
        export_environment({**settings, **inherit_environment()})
    render_hud_warnings()
    notify_if_outdated(sys.argv)

    with recorded_invocation(sys.argv, app):
        app()


app.command(name="init", help=INIT_HELP)(init_command)
app.command(name="serve", help=SERVE_HELP)(serve_command)
app.command(name="deploy", help=DEPLOY_HELP)(deploy_command)
app.command(name="eval", help=EVAL_HELP)(eval_command)
app.command(name="upload", help=UPLOAD_HELP)(upload_command)
app.add_typer(project_app, name="project")
app.add_typer(sync_app, name="sync")
app.add_typer(task_app, name="task")
app.add_typer(qa_app, name="qa")
app.add_typer(jobs_app, name="jobs")
app.add_typer(trace_app, name="trace")
app.add_typer(models_app, name="models")
app.command(
    name="set",
    help="""Save settings for the hud command to use by default.

    [not dim]Examples:
        hud set HUD_API_KEY=sk-...
        hud set HUD_API_KEY=sk-... HUD_DEFAULT_PROJECT=research --json

    Values are stored in ~/.hud/.env and have the lowest precedence: the
    process environment and a project .env override them. hud takes only names
    that start with HUD_ from either file.[/not dim]""",
)(set_command)
app.command(
    help="""Show the HUD API, user, and team the configured API key acts as.

    [not dim]Examples:
        hud whoami
        hud whoami --json[/not dim]""",
)(whoami)
app.command(
    help="""Show HUD CLI version.

    [not dim]Examples:
        hud version
        hud version --json[/not dim]""",
)(version)

if __name__ == "__main__":
    main()
