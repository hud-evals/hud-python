from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

import typer
from pydantic import BaseModel, BeforeValidator, Field
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from hud.cli import CLI, console
from hud.utils.platform import Page, PlatformClient

_AGENT_OF_TYPE = {
    "claude": "claude",
    "claude_cli": "claude",
    "openai": "codex",
    "codex_cli": "codex",
    "openai_compatible": "pi",
    "pi": "pi",
}


class GatewayProvider(BaseModel):
    name: str | None = None


class GatewayModel(BaseModel):
    id: str
    name: str | None = None
    model_name: str
    agent: Annotated[str | None, BeforeValidator(_AGENT_OF_TYPE.get)] = Field(
        default=None, validation_alias="sdk_agent_type"
    )
    is_trainable: bool = False
    provider: GatewayProvider = Field(default_factory=GatewayProvider)
    created_at: datetime | None = None
    released_at: datetime | None = None
    deprecated_at: datetime | None = None


async def list_gateway_models(platform: PlatformClient) -> list[GatewayModel]:
    """The platform's whole gateway model catalog."""
    return await platform.get_all("/models", Page[GatewayModel], limit=100)


models_app = CLI(
    name="models",
    help="List gateway models.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@models_app.command(
    "list",
    help="""List models available through the HUD inference gateway.

    Give one to hud eval or python -m hud.run with --model.

    [not dim]Examples:
        hud models list
        hud models list --json
        hud models list --quiet[/not dim]""",
)
async def list_models(
    *,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
        ),
    ] = False,
) -> Any:
    async with PlatformClient() as platform:
        catalog = await list_gateway_models(platform)
    models = sorted(catalog, key=lambda m: (m.name or m.id).lower())
    rows = [model.model_dump() for model in models]
    if quiet:
        for model in models:
            typer.echo(model.model_name)
        return rows
    if not models:
        console.stdout.print("No models found", style="yellow")
        return rows

    console.stdout.print(
        Panel.fit(Text("Available Models", style="bold cyan"), border_style="cyan")
    )
    table = Table()
    table.add_column("Name", style="cyan")
    table.add_column("Model (API)", style="green")
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Provider", style="yellow")
    table.add_column("Agent", style="magenta")
    table.add_column("Trainable", style="green", justify="center")
    for model in models:
        table.add_row(
            model.name or model.id,
            model.model_name,
            model.id,
            model.provider.name or "-",
            model.agent or "-",
            "✓" if model.is_trainable else "",
        )
    console.stdout.print(table)
    console.stdout.print(f"\nGateway: {platform.settings.gateway_url}", style="dim")
    console.stdout.print(
        f"View a model in the browser: {platform.settings.web_url}/models/<id>", style="dim"
    )
    return rows
