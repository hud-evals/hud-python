from __future__ import annotations

import asyncio
import json
import logging
import shlex
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from hud.agents import AGENTS
from hud.cli import Result, console
from hud.cli.hosted import Submission, run_hosted, submissions
from hud.cli.models import list_gateway_models
from hud.cli.tasksets import download_taskset
from hud.command import read_settings, select_tasks
from hud.environment.task import HudTask
from hud.eval.taskset import Taskset
from hud.utils.platform import PlatformClient, PlatformSettings
from hud.utils.process import run_until_terminated


async def _models(agent: str) -> dict[str, str]:
    async with PlatformClient() as platform:
        catalog = await list_gateway_models(platform)
    newest_first = sorted(
        catalog,
        key=lambda entry: entry.released_at or entry.created_at or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    return {
        f"{entry.name or entry.model_name} ({entry.model_name})": entry.model_name
        for entry in newest_first
        if entry.agent == agent and entry.deprecated_at is None
    }


async def _platform_taskset(source: str) -> Taskset[HudTask]:
    async with PlatformClient() as platform:
        return await download_taskset(platform, source)


EVAL_HELP = """Run an agent over a taskset on the HUD platform.

A tasks file (.py, .json, .jsonl) needs --runtime hosted.
To run one on this machine, use python -m hud.run tasks.py claude.

[not dim]Examples:
    hud eval "My Tasks" claude --model claude-sonnet-4-6 --all
    hud eval "My Tasks" claude --config reasoning_effort=high
    hud eval tasks.py claude --runtime hosted --yes --json
    hud eval tasks.py --runtime hosted --all --dry-run
[/not dim]"""


def eval_command(
    source: str = typer.Argument(help="Platform taskset, or tasks file (.py, .json, .jsonl)"),
    agent: str | None = typer.Argument(
        None, help=f"Agent to run ({', '.join(AGENTS)}); asked for when left out"
    ),
    *,
    all: Annotated[
        bool, typer.Option("--all", help="Run every task instead of only the first.")
    ] = False,
    task_ids: str | None = typer.Option(
        None, "--task-ids", help="Comma-separated task slugs (or 0-based indices) to run"
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Model the agent runs"),
    config: list[str] | None = typer.Option(
        None,
        "--config",
        "-c",
        metavar="KEY=VALUE",
        help="Agent setting, such as gateway=true; the value may be JSON (repeatable)",
    ),
    agent_timeout: float | None = typer.Option(
        None, "--agent-timeout", help="Agent time limit in seconds, for tasks that set none"
    ),
    group: int = typer.Option(1, "--group", min=1, help="Runs per task"),
    max_concurrent: int = typer.Option(
        30, "--max-concurrent", min=1, help="Runs the platform works on at once"
    ),
    runtime: str | None = typer.Option(
        None, "--runtime", help="hosted: run a tasks file on the platform"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List the tasks without running them.")
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompts (required in non-interactive terminals).",
        ),
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show detailed logs")] = False,
) -> Any:
    is_file = Path(source).exists()
    if runtime != "hosted" and (is_file or runtime):
        placement = ["--runtime", runtime] if runtime else []
        command = ["python", "-m", "hud.run", source, agent or "AGENT", *placement]
        raise ValueError(
            "hud eval runs only on the platform, and a tasks file only with --runtime hosted; to "
            f"run on this machine, with your other options: {shlex.join(command)}"
        )
    if agent is not None and agent not in AGENTS:
        raise ValueError(
            f"no agent is named {agent!r}: name one of {', '.join(AGENTS)}, and give a model with "
            "--model"
        )
    if not dry_run:
        PlatformSettings().require_key()
    if verbose:
        logging.basicConfig(format="%(message)s")
        logging.getLogger("hud").setLevel(logging.DEBUG)

    settings = read_settings(config or [], model)
    if agent is None and not dry_run:
        if not sys.stdin.isatty():
            raise ValueError(f"name an agent to run: {', '.join(AGENTS)}")
        agent = console.select("Select an agent:", {name: name for name in AGENTS})
        if "model" not in settings and (models := asyncio.run(_models(agent))):
            settings["model"] = console.select("Select a model:", models)

    if is_file:
        taskset = Taskset.from_file(source, HudTask)
    else:
        taskset = asyncio.run(_platform_taskset(source))
    taskset = select_tasks(taskset, task_ids, all=all)

    job_id = uuid.uuid4()
    runs: list[Submission] = []
    if agent is not None:
        kind = AGENTS[agent]
        chosen = kind.config_cls.model_validate(settings)
        runs = submissions(job_id, taskset, kind, chosen, group=group, agent_timeout=agent_timeout)
    if dry_run:
        for row in taskset:
            typer.echo(f"{row.slug}\t{row.id} {json.dumps(row.args)}")
        console.info("--dry-run: no evaluation started")
        tasks = [{"slug": row.slug, "id": row.id, "args": row.args} for row in taskset]
        return {"dry_run": True, "action": "eval", "source": source, "tasks": tasks}
    console.confirm_or_abort(
        f"Run {len(taskset)} task(s), {group} time(s) each, with {agent}?", yes=yes, default=True
    )

    console.info(f"job: {PlatformSettings().web_url}/jobs/{job_id}")
    traces = run_until_terminated(run_hosted(job_id, taskset, runs, max_concurrent=max_concurrent))
    for trace in traces:
        reward = "-" if trace.reward is None or trace.grade_error else f"{trace.reward:.3f}"
        error = trace.error or trace.grade_error or ""
        typer.echo(f"{trace.status}  {reward}  {trace.task_slug}  {trace.id}  {error}".rstrip())
    graded = [t.reward for t in traces if t.reward is not None and t.grade_error is None]
    mean = sum(graded) / len(graded) if graded else None
    typer.echo("none graded" if mean is None else f"mean reward {mean:.3f}")
    rows = [trace.model_dump(mode="json") for trace in traces]
    summary = {"job_id": str(job_id), "mean_reward": mean, "traces": rows}
    return Result(summary) if mean is None else summary
