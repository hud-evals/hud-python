from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt
from rich.table import Table
from rich.text import Text

from hud.cli import CliError

if TYPE_CHECKING:
    from collections.abc import Mapping

GOLD = "rgb(192,150,12)"
DIM = "bright_black"

stdout = Console(markup=False, highlight=False, emoji=False)
stderr = Console(stderr=True, markup=False, highlight=False, emoji=False)


def header(title: str, icon: str = "🚀") -> None:
    label = f"{icon} {title}" if icon else title
    stderr.print(Panel.fit(Text(label, style="bold"), border_style=GOLD))


def section_title(title: str) -> None:
    stderr.print(f"\n{title}", style=f"bold {GOLD}")


def success(message: str) -> None:
    stderr.print(f"\u2714 {message}", style="rgb(60,140,80)")


def error(message: str) -> None:
    stderr.print(f"\u2716 {message}", style="rgb(205,92,92) not bold")


def warning(message: str) -> None:
    stderr.print(f"\u26a0 {message}", style="rgb(218,165,32) not bold")


def info(message: str) -> None:
    stderr.print(message, style="bright_white not bold")


def dim_info(label: str, value: str) -> None:
    stderr.print(Text.assemble((label, DIM), f" {value}"))


def key_value_table(data: Mapping[str, str]) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Key", style=DIM, no_wrap=True)
    table.add_column("Value")
    for key, value in data.items():
        table.add_row(key, value)
    return table


def progress_message(message: str) -> None:
    stderr.print(message, style=DIM)


def hint(message: str) -> None:
    stderr.print(f"💡 Hint: {message}", style="rgb(181,137,0)")


def command_example(command: str, description: str) -> None:
    stderr.print(
        Text.assemble("  ", (command, "rgb(108,113,196)"), "  ", (f"# {description}", DIM))
    )


def select[T](message: str, choices: Mapping[str, T], *, spaced: bool = False) -> T:
    """Ask for one of the labels in ``choices`` and return its value."""
    stderr.print(message, style="bold")
    for number, label in enumerate(choices, start=1):
        if spaced and number > 1:
            stderr.print()
        stderr.print(Text.assemble("  ", (str(number), GOLD), f" {label}"))
    prompt = IntPrompt(
        "Number",
        console=stderr,
        choices=[str(number) for number in range(1, len(choices) + 1)],
        show_choices=False,
    )
    try:
        number = prompt(default=1)
    except (KeyboardInterrupt, EOFError):
        raise typer.Exit(1) from None
    return list(choices.values())[number - 1]


def confirm(message: str, *, default: bool = True) -> bool:
    """Prompt for a yes/no confirmation; Ctrl+C / EOF answers no."""
    try:
        return Confirm.ask(Text(message), console=stderr, default=default)
    except (KeyboardInterrupt, EOFError):
        return False


def confirm_or_abort(message: str, *, yes: bool, default: bool) -> None:
    """Ask ``message`` unless ``yes``, and exit on a no."""
    if yes:
        return
    if not sys.stdin.isatty():
        raise CliError(
            error="usage",
            message="Confirmation required in a non-interactive terminal.",
            suggestion="Re-run with --yes to continue.",
        )
    if not confirm(message, default=default):
        info("Cancelled.")
        raise typer.Exit(0)
