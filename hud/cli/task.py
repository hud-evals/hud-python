"""``hud task``: the tasks a source exposes."""

from __future__ import annotations

import json
from typing import Any

import typer

from hud.cli import CLI
from hud.eval.taskset import Taskset

task_app = CLI(
    help="List the tasks a source exposes.",
    rich_markup_mode="rich",
)


@task_app.command("list")
def list_command(
    source: str = typer.Option(".", "--source", "-s", help="Env source (.py/dir/JSON)."),
    quiet: bool = typer.Option(
        False, "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
    ),
) -> Any:
    """List the tasks (slug + task id + args) exposed by a source.

    [not dim]Examples:
        hud task list
        hud task list --json
        hud task list --quiet[/not dim]
    """
    items = [
        {"slug": slug, "id": task.id, "args": task.args}
        for slug, task in Taskset.from_file(source).items()
    ]
    for item in items:
        if quiet:
            typer.echo(item["slug"])
        else:
            args = f" {json.dumps(item['args'])}" if item["args"] else ""
            typer.echo(f"{item['slug']}\t{item['id']}{args}")
    return items
