from __future__ import annotations

from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt
from rich.table import Table

if TYPE_CHECKING:
    from collections.abc import Mapping

GOLD = "rgb(192,150,12)"
DIM = "bright_black"

stdout = Console()
stderr = Console(stderr=True, highlight=False)


def header(title: str, icon: str = "🚀") -> None:
    label = f"{icon} [bold]{title}[/bold]" if icon else f"[bold]{title}[/bold]"
    stderr.print(Panel.fit(label, border_style=GOLD))


def section_title(title: str) -> None:
    stderr.print(f"\n[bold {GOLD}]{title}[/bold {GOLD}]")


def success(message: str) -> None:
    stderr.print(f"\u2714 {message}", style="rgb(60,140,80)", markup=False)


def error(message: str) -> None:
    stderr.print(f"\u2716 {message}", style="rgb(205,92,92) not bold", markup=False)


def warning(message: str) -> None:
    stderr.print(f"\u26a0 {message}", style="rgb(218,165,32) not bold", markup=False)


def info(message: str) -> None:
    stderr.print(message, style="bright_white not bold", markup=False)


def dim_info(label: str, value: str) -> None:
    stderr.print(f"[{DIM} not bold]{escape(label)}[/{DIM} not bold] [default]{escape(value)}")


def key_value_table(data: Mapping[str, str]) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Key", style=DIM, no_wrap=True)
    table.add_column("Value")
    for key, value in data.items():
        table.add_row(key, value)
    return table


def progress_message(message: str) -> None:
    stderr.print(message, style=DIM, markup=False)


def hint(message: str) -> None:
    stderr.print(f"💡 Hint: {message}", style="rgb(181,137,0)", markup=False)


def command_example(command: str, description: str) -> None:
    stderr.print(f"  [rgb(108,113,196)]{command}[/]  [{DIM}]# {description}[/{DIM}]")


def select[T](message: str, choices: Mapping[str, T], *, spaced: bool = False) -> T:
    """Print the labels in ``choices`` numbered and return what the one picked maps to."""
    stderr.print(f"[bold]{escape(message)}[/bold]")
    for number, label in enumerate(choices, start=1):
        if spaced and number > 1:
            stderr.print()
        stderr.print(f"  [{GOLD}]{number}[/{GOLD}] {escape(label)}")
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
        return Confirm.ask(message, console=stderr, default=default)
    except (KeyboardInterrupt, EOFError):
        return False
