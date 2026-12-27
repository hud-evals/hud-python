from __future__ import annotations

import json
import shlex
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

import typer

from hud.agents import AGENTS
from hud.cli import CLI, Result
from hud.cli.hosted import run_hosted, submissions
from hud.cli.hud_console import HUDConsole
from hud.cli.models import list_gateway_models
from hud.cli.tasksets import download_taskset, get_taskset
from hud.environment.task import HudTask
from hud.eval.command import (
    CONFIG_HELP,
    JobReport,
    agent_settings,
    select_rows,
    show_logs,
    split_ids,
)
from hud.eval.taskset import Taskset
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

hud_console = HUDConsole()


def _pick_model(agent: str) -> str | None:
    models = {
        f"{entry.name or entry.model_name} ({entry.model_name})": entry.model_name
        for entry in sorted(list_gateway_models(), key=lambda entry: entry.recency, reverse=True)
        if entry.sdk_agent_type == agent and entry.deprecated_at is None
    }
    return hud_console.select("Select a model:", models, default=0) if models else None


def _list_rows(source: str, taskset: Taskset[HudTask]) -> dict[str, Any]:
    for row in taskset:
        args = f" {json.dumps(row.args)}" if row.args else ""
        typer.echo(f"{row.slug}\t{row.id}{args}")
    hud_console.info("--dry-run: no evaluation started")
    tasks = [{"slug": row.slug, "id": row.id, "args": row.args} for row in taskset]
    return {"dry_run": True, "action": "eval", "source": source, "tasks": tasks}


EVAL_HELP = """Run an agent over a taskset on the HUD platform.

A tasks file (tasks.py, a directory, or JSON/JSONL) needs --runtime hosted.
To run one on this machine, use python -m hud.eval tasks.py claude.

[not dim]Examples:
    hud eval "My Tasks" claude --model claude-sonnet-4-6 --all
    hud eval "My Tasks" claude --config reasoning_effort=high
    hud eval tasks.py claude --runtime hosted --yes --json
    hud eval tasks.py --runtime hosted --all --dry-run  # The rows it would run, nothing more
[/not dim]"""


def eval_command(
    source: str = typer.Argument(help="Platform taskset, or tasks file (.py, .json, .jsonl)"),
    agent: str | None = typer.Argument(None, help=f"Agent to run ({', '.join(AGENTS)})"),
    *,
    all: Annotated[
        bool, typer.Option("--all", help="Run every task instead of only the first.")
    ] = False,
    model: str | None = typer.Option(None, "--model", "-m", help="Model the agent runs"),
    config: list[str] | None = typer.Option(None, "--config", "-c", help=CONFIG_HELP),
    agent_timeout: float | None = typer.Option(
        None, "--agent-timeout", help="Seconds the agent gets on a task that sets no timeout"
    ),
    max_concurrent: int = typer.Option(
        30, "--max-concurrent", min=1, help="Runs the platform works on at once"
    ),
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
    runtime: str | None = typer.Option(
        None,
        "--runtime",
        help="hosted, the only placement: the platform runs the whole rollout. A tasks file needs "
        "it; a platform taskset has it by default.",
    ),
) -> dict[str, Any] | Result:
    if agent is not None and agent not in AGENTS:
        raise ValueError(
            f"no agent is named {agent!r}: name one of {', '.join(AGENTS)}, and give a model with "
            "--model"
        )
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

    if agent is None and dry_run:
        return _list_rows(source, taskset)

    settings = agent_settings(config or [], model=model)
    if agent is None:
        if not sys.stdin.isatty():
            raise ValueError(f"name an agent to run: {', '.join(AGENTS)}")
        agent = hud_console.select("Select an agent:", {name: name for name in AGENTS}, default=0)
        if "model" not in settings and (picked := _pick_model(agent)):
            settings["model"] = picked
    kind = AGENTS[agent]
    chosen = kind(kind.config_cls.model_validate(settings))

    runs = submissions(taskset, chosen, group=group_size, agent_timeout=agent_timeout)

    if dry_run:
        return _list_rows(source, taskset)
    CLI.confirm_or_abort(
        f"Run {len(taskset)} task(s), {group_size} time(s) each, with {agent}?",
        yes=yes,
        default=True,
    )
    job_id = uuid.uuid4()
    hud_console.info(f"job: {platform.web_url}/jobs/{job_id}")
    started = time.monotonic()
    reports = run_until_terminated(
        run_hosted(
            platform,
            runs,
            job_id=job_id,
            name=taskset.name,
            taskset_id=taskset.taskset_id,
            max_concurrent=max_concurrent,
        )
    )
    report = JobReport(
        job_id=job_id.hex,
        source=source,
        elapsed_seconds=time.monotonic() - started,
        runs=reports,
    )
    typer.echo(report)
    document = report.model_dump(mode="json")
    return document if report.error_count < report.run_count else Result(document)
