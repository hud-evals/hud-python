from __future__ import annotations

import json
import logging
import shlex
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich import box
from rich.table import Table

from hud.agents import RUNNABLE_AGENTS
from hud.cli import CLI, CliError, Result
from hud.cli.hosted import hosted_rollout
from hud.cli.hud_console import HUDConsole
from hud.cli.tasksets import download_taskset
from hud.environment.task import hud_rows
from hud.eval.command import read_agent, report, select_tasks
from hud.eval.taskset import Taskset, run_job
from hud.utils.gateway import list_gateway_models
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

if TYPE_CHECKING:
    from hud.eval.command import ResolvedAgent
    from hud.eval.job import Job

hud_console = HUDConsole()


def _pick_agent(config: list[str], model: str | None) -> ResolvedAgent:
    name = hud_console.select(
        "Select an agent:", {agent.value: agent for agent in RUNNABLE_AGENTS}, default=0
    )
    picked = read_agent(name, config, model=model)
    if "model" in picked.config or not picked.type.calls_model:
        return picked
    models = sorted(
        (
            entry
            for entry in list_gateway_models()
            if entry.sdk_agent_type == picked.type
            and entry.deprecated_at is None
            and entry.model_name
        ),
        key=lambda entry: entry.recency,
        reverse=True,
    )
    if not models:
        raise ValueError(f"The model catalog has no {picked.type} models.")
    entry = hud_console.select(
        "Select a model:",
        {f"{model.name or model.model_name} ({model.model_name})": model for model in models},
        default=0,
    )
    picked.config["model"] = entry.model_name
    if entry.name:
        picked.config["model_name"] = entry.name
    return picked


def _print_results(job: Job, *, source: str, elapsed: float) -> None:
    hud_console.print(f"\n[bold]'{source}' Results[/bold]")
    hud_console.print(f"  [dim]Runs:[/dim] {len(job.traces)}")
    hud_console.print(f"  [dim]Time:[/dim] {elapsed:.1f}s")
    if len(job.errors) < len(job.traces):
        hud_console.print(f"  [dim]Mean reward:[/dim] [green]{job.reward:.3f}[/green]")
    else:
        hud_console.print("  [dim]Mean reward:[/dim] [red]no graded traces[/red]")
    if job.errors:
        hud_console.print(f"  [dim]Errors:[/dim] [red]{len(job.errors)}[/red]")
    failed_mid_run = sum(trace.is_error and trace.grade is not None for trace in job.traces)
    if failed_mid_run:
        hud_console.print(f"  [dim]Failed mid-run, graded:[/dim] [yellow]{failed_mid_run}[/yellow]")
    if len(job.traces) <= 50:
        details = Table(title="Details", show_header=True, header_style="bold")
        details.add_column("#", style="dim", justify="right", width=4)
        details.add_column("Task", style="dim")
        details.add_column("Reward", justify="right", style="green", width=8)
        for index, trace in enumerate(job.traces):
            reward = "[red]error[/red]" if trace.grade is None else f"{trace.grade.reward:.3f}"
            details.add_row(str(index), trace.slug, reward)
        hud_console.print(details)
    hud_console.print()


EVAL_HELP = """Run an agent over a taskset on the HUD platform.

A tasks file (tasks.py, a directory, or JSON/JSONL) needs --runtime hosted.
To run one on this machine, use python -m hud.eval tasks.py claude.

[not dim]Examples:
    hud eval "My Tasks" claude-sonnet-4-6 --all
    hud eval "My Tasks" claude --config max_tokens=32768
    hud eval tasks.py claude --runtime hosted --yes --json
    hud eval tasks.py --runtime hosted --all --dry-run  # The rows it would run, nothing more
[/not dim]"""


def eval_command(
    source: str = typer.Argument(help="Platform taskset, or tasks file (.py, .json, .jsonl)"),
    agent: str | None = typer.Argument(
        None,
        help=f"Model name (e.g. claude-sonnet-4-6) or agent type ({', '.join(RUNNABLE_AGENTS)})",
    ),
    *,
    all: Annotated[
        bool, typer.Option("--all", help="Run every task instead of only the first.")
    ] = False,
    model: str | None = typer.Option(None, "--model", "-m", help="Model name"),
    config: list[str] | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Agent config: key=value for the selected agent, or <agent>.key=value for one agent "
        "(claude.max_tokens=32768); the value read as JSON when it parses (5, true, {...}), "
        "else as text",
    ),
    agent_timeout: float | None = typer.Option(
        None, "--agent-timeout", help="Seconds the agent gets on a task that sets no timeout"
    ),
    max_concurrent: int = typer.Option(30, "--max-concurrent", help="Max concurrent tasks"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show detailed logs")] = False,
    group_size: int = typer.Option(1, "--group", help="Runs per task"),
    task_ids: str | None = typer.Option(
        None,
        "--task-ids",
        help="Comma-separated task slugs (or 0-based indices) to run",
    ),
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompts (required in non-interactive terminals).",
        ),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the planned action without making changes.")
    ] = False,
    gateway: Annotated[
        bool, typer.Option("--gateway", "-g", help="Route LLM API calls through HUD Gateway")
    ] = False,
    runtime: str | None = typer.Option(
        None,
        "--runtime",
        help="hosted, the only placement: the platform runs the whole rollout. A tasks file needs "
        "it; a platform taskset has it by default.",
    ),
) -> dict[str, Any] | Result:
    from_file = Path(source).exists()
    if runtime != "hosted" and (from_file or runtime is not None):
        local = (
            f"run python -m hud.eval {shlex.quote(source)}"
            if from_file
            else f"export it with hud sync tasks {shlex.quote(source)} --export tasks.json, then "
            "run python -m hud.eval tasks.json, with --runtime hud for its deployed environments"
        )
        raise CliError(
            "usage",
            f"hud eval runs only on the HUD platform. To run {source} from this machine, {local}.",
            suggestion="Pass --runtime hosted to run it on the platform.",
            input={"source": source, "runtime": runtime},
        )
    hud_console.info("Initializing evaluation...")
    resolved = None if agent is None else read_agent(agent, config or [], model=model)
    if not dry_run:
        PlatformClient.from_settings().require_key()

    selected = [item.strip() for item in (task_ids or "").split(",") if item.strip()] or None
    if from_file:
        hud_console.info(f"Loading tasks file: {source}")
        taskset = Taskset.from_file(source)
    else:
        hud_console.info(f"Loading platform taskset: {source}")
        taskset = download_taskset(PlatformClient.from_settings(), source)
    taskset = select_tasks(taskset, selected or (), every=all)
    rows = hud_rows(taskset)
    hud_console.info(f"Loaded {len(rows)} task(s)")

    if dry_run:
        for row in rows:
            args = f" {json.dumps(row.args)}" if row.args else ""
            typer.echo(f"{row.slug}\t{row.id}{args}")
        hud_console.info("--dry-run: no evaluation started")
        return {
            "dry_run": True,
            "action": "eval",
            "source": source,
            "tasks": [{"slug": row.slug, "id": row.id, "args": row.args} for row in rows],
            "agent": resolved.type if resolved else None,
            "model": resolved.config.get("model") if resolved else model,
            "runtime": "hosted",
            "remote": True,
            "all": all,
            "max_concurrent": max_concurrent,
            "group_size": group_size,
            "task_ids": selected,
        }

    if resolved is None:
        resolved = _pick_agent(config or [], model)
    if gateway:
        resolved.config["gateway"] = True

    shown: dict[str, Any] = {"source": source, "agent": resolved.type}
    if selected:
        shown["task_ids"] = ", ".join(selected[:5]) + ("..." if len(selected) > 5 else "")
    shown |= {"all": all, "max_concurrent": max_concurrent}
    if agent_timeout is not None:
        shown["agent_timeout"] = f"{agent_timeout:g}s"
    if group_size > 1:
        shown["group_size"] = group_size
    table = Table(title="Evaluation Settings", title_style="bold cyan", box=box.ROUNDED)
    table.add_column("Setting", style="yellow")
    table.add_column("Value", style="green")
    for name, value in shown.items():
        table.add_row(name, str(value))
    table.add_row("", "")
    table.add_row(f"[dim]{resolved.type} config[/dim]", "")
    for name, value in resolved.config.items():
        table.add_row(f"  {name}", str(value))
    hud_console.print(table)
    CLI.confirm_or_abort("Proceed?", yes=yes, default=True)

    if verbose:
        logging.basicConfig(format="%(asctime)s - %(name)s - %(message)s")
        logging.getLogger("hud").setLevel(logging.DEBUG)
    if len(rows) > 1 or group_size > 1:
        hud_console.info(
            f"Running evaluation (max_concurrent: {max_concurrent}, group_size: {group_size})"
        )
    job_logger = logging.getLogger("hud.eval.job")
    job_logger.addHandler(logging.StreamHandler())
    job_logger.setLevel(logging.INFO)
    job_logger.propagate = False

    started = time.monotonic()
    job = run_until_terminated(
        run_job(
            taskset,
            resolved.type.cls.load(resolved.config),
            start=hosted_rollout,
            group=group_size,
            max_concurrent=max_concurrent,
            agent_timeout=agent_timeout,
        )
    )
    elapsed = time.monotonic() - started
    _print_results(job, source=source, elapsed=elapsed)
    result = report(job, taskset, source=source, elapsed=elapsed)
    return result if len(job.errors) < len(job.traces) else Result(result)
