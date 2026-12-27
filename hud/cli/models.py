from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

import typer
from pydantic import BaseModel, BeforeValidator, Field
from rich.panel import Panel
from rich.table import Table

from hud.cli import CLI
from hud.cli.hud_console import HUDConsole
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import Page, PlatformClient

hud_console = HUDConsole()

_AGENTS = {
    "claude": "claude",
    "claude_cli": "claude",
    "openai": "codex",
    "codex_cli": "codex",
    "openai_compatible": "pi",
    "pi": "pi",
}


class GatewayProviderInfo(BaseModel):
    name: str | None = None


class GatewayModelInfo(BaseModel):
    id: str
    name: str | None = None
    model_name: str
    sdk_agent_type: Annotated[str | None, BeforeValidator(_AGENTS.get)] = None
    is_trainable: bool = False
    provider: GatewayProviderInfo = Field(default_factory=GatewayProviderInfo)
    created_at: datetime | None = None
    released_at: datetime | None = None
    deprecated_at: datetime | None = None

    @property
    def recency(self) -> datetime:
        return self.released_at or self.created_at or datetime.min.replace(tzinfo=UTC)


def list_gateway_models() -> list[GatewayModelInfo]:
    """The platform's whole gateway model catalog."""
    platform = PlatformClient.from_settings()
    models: list[GatewayModelInfo] = []
    while True:
        page = platform.get(
            "/models", Page[GatewayModelInfo], params={"limit": 100, "offset": len(models)}
        )
        models.extend(page.items)
        if len(models) >= page.total:
            return models
        if not page.items:
            raise HudRequestError("Models API returned an empty page before the reported total")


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

    Give one to hud eval or python -m hud.eval with --model.

    [not dim]Examples:
        hud models list
        hud models list --json
        hud models list --quiet[/not dim]""",
)
def list_models(
    *,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
        ),
    ] = False,
) -> Any:
    models = sorted(list_gateway_models(), key=lambda m: (m.name or m.id).lower())
    rows = [model.model_dump() for model in models]
    if quiet:
        for model in models:
            typer.echo(model.model_name)
        return rows
    if not models:
        hud_console.stdout.print("[yellow]No models found[/yellow]")
        return rows

    hud_console.stdout.print(
        Panel.fit("[bold cyan]Available Models[/bold cyan]", border_style="cyan")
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
            model.sdk_agent_type or "-",
            "✓" if model.is_trainable else "",
        )
    hud_console.stdout.print(table)
    hud_console.stdout.print(f"\n[dim]Gateway: {PlatformClient.from_settings().gateway_url}[/dim]")
    web = PlatformClient.from_settings().web_url
    hud_console.stdout.print(f"[dim]View a model in the browser: {web}/models/<id>[/dim]")
    return rows
