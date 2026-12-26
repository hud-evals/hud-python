from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Annotated, Any

import typer

from hud.agents import RUNNABLE_AGENTS
from hud.cli import CLI, Result
from hud.cli.hosted import hosted_rollout
from hud.cli.hud_console import HUDConsole
from hud.cli.tasksets import download_taskset, get_taskset
from hud.environment.task import HudTask
from hud.eval.command import (
    check_run,
    load_agent,
    run_and_report,
    select_rows,
    show_logs,
    split_ids,
)
from hud.eval.taskset import Taskset, run_job
from hud.utils.gateway import list_gateway_models
from hud.utils.platform import PlatformClient

hud_console = HUDConsole()


def _pick_agent(model: str | None) -> tuple[str, str | None]:
    kind = hud_console.select(
        "Select an agent:", {agent.value: agent for agent in RUNNABLE_AGENTS}, default=0
    )
    if model or not kind.calls_model:
        return kind, model
    models = sorted(
        (
            entry
            for entry in list_gateway_models()
            if entry.sdk_agent_type == kind and entry.deprecated_at is None
        ),
        key=lambda entry: entry.recency,
        reverse=True,
    )
    if not models:
        raise ValueError(f"The model catalog has no {kind} models.")
    picked = hud_console.select(
        "Select a model:",
        {
            f"{entry.name or entry.model_name} ({entry.model_name})": entry.model_name
            for entry in models
        },
        default=0,
    )
    return kind, picked


EVAL_HELP = """Run an agent over a taskset on the HUD platform.

A tasks file (tasks.py, a directory, or JSON/JSONL) needs --runtime hosted.
To run one on this machine, use python -m hud.eval tasks.py claude.

[not dim]Examples:
    hud eval "My Tasks" claude-sonnet-4-6 --all
    hud eval "My Tasks" claude --config reasoning_effort=high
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
        help="A setting of the agent, as key=value (reasoning_effort=high); the value is read as "
        "JSON when it parses (5, true, {...}), else as text",
    ),
    agent_timeout: float | None = typer.Option(
        None, "--agent-timeout", help="Seconds the agent gets on a task that sets no timeout"
    ),
    max_concurrent: int = typer.Option(30, "--max-concurrent", min=1, help="Max concurrent tasks"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show detailed logs")] = False,
    group_size: int = typer.Option(1, "--group", min=1, help="Runs per task"),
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
    is_file = Path(source).exists()
    if runtime != "hosted" and (is_file or runtime):
        placement = ["--runtime", runtime] if runtime else []
        command = ["python", "-m", "hud.eval", source, agent or "AGENT", *placement]
        raise ValueError(
            "hud eval runs only on the platform, and a tasks file only with --runtime hosted; to "
            f"run on this machine, with your other options: {shlex.join(command)}"
        )
    platform = PlatformClient.from_settings()
    if not dry_run:
        platform.require_key()
    show_logs(verbose=verbose)

    if is_file:
        taskset = Taskset.from_file(source, HudTask)
    else:
        taskset = download_taskset(platform, get_taskset(platform, source).id)
    taskset = select_rows(taskset, split_ids(task_ids or ""), every=all)

    if dry_run:
        if agent:
            chosen = load_agent(agent, config or [], model=model, gateway=gateway)
            check_run(chosen, taskset, agent_timeout)
        for row in taskset:
            args = f" {json.dumps(row.args)}" if row.args else ""
            typer.echo(f"{row.slug}\t{row.id}{args}")
        hud_console.info("--dry-run: no evaluation started")
        tasks = [{"slug": row.slug, "id": row.id, "args": row.args} for row in taskset]
        return {"dry_run": True, "action": "eval", "source": source, "tasks": tasks}

    if agent is None:
        agent, model = _pick_agent(model)
    chosen = load_agent(agent, config or [], model=model, gateway=gateway)
    CLI.confirm_or_abort(
        f"Run {len(taskset)} task(s), {group_size} time(s) each, with {agent}?",
        yes=yes,
        default=True,
    )
    evaluation = run_job(
        taskset,
        chosen,
        start=hosted_rollout,
        group=group_size,
        max_concurrent=max_concurrent,
        agent_timeout=agent_timeout,
    )
    report = run_and_report(evaluation, taskset, source=source)
    typer.echo(report)
    result = report.model_dump(mode="json")
    return result if report.mean_reward is not None else Result(result)
