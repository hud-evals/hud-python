from __future__ import annotations

import contextlib
import json
import logging
import time
from collections import defaultdict
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import typer
from rich import box
from rich.table import Table

from hud.agents import AgentType
from hud.cli import CLI, CliError, Result, parse_key_value
from hud.cli.hud_console import HUDConsole
from hud.cli.tasksets import download_taskset, get_taskset
from hud.eval.taskset import Taskset, hud_rows
from hud.runtimes.docker import DockerRuntime
from hud.runtimes.hosted import HostedRuntime
from hud.runtimes.hud import HUDRuntime
from hud.runtimes.local import SubprocessRuntime
from hud.runtimes.modal import ModalRuntime
from hud.telemetry import trace_dir
from hud.types.content import TextContent
from hud.types.runtime import Runtime
from hud.types.trace import UserStep
from hud.utils.gateway import list_gateway_models, resolve_gateway_model
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

if TYPE_CHECKING:
    from hud.environment.task import HudTask
    from hud.eval.job import Job
    from hud.types.runtime import Provider

hud_console = HUDConsole()


_RUNNABLE_AGENTS = tuple(agent for agent in AgentType if agent is not AgentType.GEMINI)


class Placement(StrEnum):
    LOCAL = "local"
    HUD = "hud"
    HOSTED = "hosted"
    DOCKER = "docker"
    MODAL = "modal"


def _load(source: str, task_ids: list[str] | None, *, every: bool) -> Taskset:
    if Path(source).exists():
        hud_console.info(f"Loading tasks from: {source}")
        taskset = Taskset.from_file(source)
    else:
        hud_console.info(f"Loading platform taskset: {source}")
        platform = PlatformClient.from_settings()
        taskset = download_taskset(platform, get_taskset(platform, source).id)
    if not taskset:
        raise ValueError(
            f"No runnable Tasks found in {source}. Define a `hud.Environment` with "
            "`@env.template` and expose Tasks (for example, `t = my_task(arg=...)`)."
        )
    rows = hud_rows(taskset)
    if task_ids:
        rows = [
            row
            for index, row in enumerate(rows)
            if not {row.slug, row.id, str(index)}.isdisjoint(task_ids)
        ]
        if not rows:
            raise ValueError(f"No tasks matching: {', '.join(task_ids)}")
        hud_console.info(f"Filtered to {len(rows)} task(s)")
    elif not every and len(rows) > 1:
        hud_console.warning(
            f"Running only 1 of {len(rows)} tasks (the first). "
            f"Add --all to run all {len(rows)}, or --task-ids to pick specific ones."
        )
        rows = rows[:1]
    hud_console.info(f"Loaded {len(rows)} task(s)")
    return taskset.filter(row.slug for row in rows)


def _pick_agent(model: str | None) -> tuple[AgentType, dict[str, Any]]:
    agent_type = hud_console.select(
        "Select an agent:", {agent.value: agent for agent in _RUNNABLE_AGENTS}, default=0
    )
    if model is not None or not agent_type.calls_model:
        return agent_type, {}
    if PlatformClient.from_settings().api_key is None:
        hud_console.info(
            f"Using the {agent_type.value} agent's default model "
            f"({agent_type.cls.config_cls.model_fields['model'].default}); "
            "set HUD_API_KEY to pick from the catalog."
        )
        return agent_type, {}
    models = sorted(
        (
            entry
            for entry in list_gateway_models()
            if entry.sdk_agent_type == agent_type.value
            and entry.deprecated_at is None
            and entry.model_name
        ),
        key=lambda entry: entry.recency,
        reverse=True,
    )
    if not models:
        raise ValueError(f"The model catalog has no {agent_type.value} models.")
    picked = hud_console.select(
        "Select a model:",
        {f"{entry.name or entry.model_name} ({entry.model_name})": entry for entry in models},
        default=0,
    )
    return agent_type, {
        "model": picked.model_name,
        **({"model_name": picked.name} if picked.name else {}),
    }


def _provider(runtime: str, source: str, rows: list[HudTask]) -> Provider | HostedRuntime:
    match runtime:
        case Placement.HOSTED:
            return HostedRuntime()
        case Placement.DOCKER:
            return DockerRuntime()
        case Placement.MODAL:
            return ModalRuntime()
        case _ if runtime.startswith("tcp://"):
            return Runtime(runtime)

    path = Path(source).resolve()
    directory = path if path.is_dir() else path.parent
    deployed: dict[str, HUDRuntime] = {}

    def provider(row: HudTask) -> Provider:
        config = row.runtime_config
        if runtime == Placement.HUD:
            return deployed.setdefault(row.env, HUDRuntime(row.env))
        if config is not None and (config.image is not None or config.compose is not None):
            return DockerRuntime()
        if path.exists():
            live = row.environment is not None
            return SubprocessRuntime(path if live else directory, row.env)
        raise ValueError(
            f"{source} is a platform taskset, so there is no env source to spawn "
            "locally. Run it with --runtime hosted, --runtime hud, or "
            "--runtime tcp://host:port."
        )

    verifiers = [row.verifier for row in rows if row.verifier is not None]
    for row in (*rows, *(judge for judge in verifiers if judge.runtime_config is not None)):
        provider(row)
    return lambda task: provider(cast("HudTask", task))(task)


def _print_results(source: str, job: Job, elapsed: float, *, hosted: bool) -> None:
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
    if not hosted and (local := trace_dir()) is not None:
        hud_console.print(f"  [dim]Local traces:[/dim] {local}")
    if len(job.traces) <= 50:
        details = Table(title="Details", show_header=True, header_style="bold")
        details.add_column("#", style="dim", justify="right", width=4)
        details.add_column("Prompt", style="dim", max_width=35)
        details.add_column("Answer", style="dim", max_width=35)
        details.add_column("Reward", justify="right", style="green", width=8)
        for index, trace in enumerate(job.traces):
            asked = next((step.messages for step in trace.steps if isinstance(step, UserStep)), [])
            prompt = " ".join(
                part.content.text
                if isinstance(part.content, TextContent)
                else f"[{part.content.type}]"
                for part in asked
            )
            cells = []
            for text in (prompt, trace.content or ""):
                flat = text.replace("\n", " ").strip()
                cells.append((flat[:33] + ".." if len(flat) > 35 else flat) or "—")
            reward = "[red]error[/red]" if trace.grade is None else f"{trace.grade.reward:.3f}"
            details.add_row(str(index), *cells, reward)
        hud_console.print(details)
    hud_console.print()


EVAL_HELP = """Run an agent over a tasks file or a platform taskset.

A tasks file (tasks.py, a directory, or JSON/JSONL beside its env source) runs
locally, each rollout in a fresh subprocess; a platform taskset runs hosted.

[not dim]Examples:
    hud eval tasks.py claude-sonnet-4-6
    hud eval tasks.py claude
    hud eval "My Tasks" claude-sonnet-4-6 --all    # Platform taskset, run on the platform
    hud eval tasks.py claude --config max_tokens=32768
    hud eval tasks.py claude --gateway             # Route LLM calls through HUD Gateway
    hud eval tasks.json claude-sonnet-4-6 --runtime hud  # Use the HUD runtime tunnel
    hud eval tasks.json claude-sonnet-4-6 --runtime hosted  # Execute the rollout remotely
    hud eval tasks.py claude --yes --json
    hud eval tasks.py --all --dry-run             # The rows it would run, nothing more
    hud eval tasks.py claude --dry-run --json[/not dim]"""


def eval_command(
    source: str | None = typer.Argument(None, help="Tasks file (.py, .json) or platform taskset"),
    agent: str | None = typer.Argument(
        None,
        help=f"Model name (e.g. claude-sonnet-4-6) or agent type ({', '.join(_RUNNABLE_AGENTS)})",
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
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose output")] = False,
    very_verbose: Annotated[bool, typer.Option("--very-verbose", "-vv", help="Debug logs")] = False,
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
        help="Placement: local (subprocess/Docker per row), hud (runtime tunnel), hosted (whole "
        "rollout on the platform), docker, modal, or a tcp:// url. "
        "Default: local for a tasks file; hosted for a platform taskset.",
    ),
) -> dict[str, Any] | Result:
    hud_console.info("Initializing evaluation...")
    agent_type: AgentType | None = None
    if agent in {member.value for member in AgentType}:
        agent_type = AgentType(agent)
    elif agent is not None:
        entry = resolve_gateway_model(agent)
        agent_type, model = AgentType(entry.sdk_agent_type), model or entry.model_name
    sections: dict[AgentType, dict[str, Any]] = defaultdict(dict)
    for item in config or []:
        parsed = parse_key_value(item)
        if parsed is None:
            raise ValueError(f"--config expects key=value, got {item!r}")
        key, value = parsed
        section, sep, param = key.partition(".")
        if sep:
            configured = AgentType(section)
        elif agent_type is not None:
            configured, param = agent_type, key
        else:
            raise ValueError(
                f"--config {key}=... needs an agent; pass one or write <agent>.{key}=..."
            )
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(value)
        sections[configured][param] = value

    if source is None:
        if dry_run:
            raise CliError("usage", "Dry-run requires an explicit task source.")
        names = sorted(
            path.name
            for path in Path.cwd().iterdir()
            if path.suffix in (".json", ".jsonl") and not path.name.startswith(".")
        )
        if not names:
            raise FileNotFoundError("No task JSON or JSONL files found in current directory")
        source = (
            names[0]
            if len(names) == 1
            else hud_console.select("Select a tasks file", {name: name for name in names})
        )
        hud_console.success(f"Selected: {source}")
    if runtime is None:
        runtime = Placement.LOCAL if Path(source).exists() else Placement.HOSTED
    elif runtime not in {*Placement} and not runtime.startswith("tcp://"):
        raise ValueError(f"--runtime takes {', '.join(Placement)} or a tcp:// url, got {runtime!r}")
    if not dry_run and (gateway or runtime in (Placement.HUD, Placement.HOSTED)):
        PlatformClient.from_settings().require_key()

    selected = [item.strip() for item in (task_ids or "").split(",") if item.strip()] or None
    taskset = _load(source, selected, every=all)
    rows = hud_rows(taskset)
    provider = _provider(runtime, source, rows)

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
            "agent": agent_type,
            "model": model or (sections[agent_type].get("model") if agent_type else None),
            "runtime": runtime,
            "remote": runtime == Placement.HOSTED,
            "all": all,
            "max_concurrent": max_concurrent,
            "group_size": group_size,
            "task_ids": selected,
        }

    picked: dict[str, Any] = {}
    if agent_type is None:
        agent_type, picked = _pick_agent(model)
    agent_config = {**sections[agent_type], **picked}
    if model:
        agent_config["model"] = model
    if gateway:
        agent_config["gateway"] = True

    shown: dict[str, Any] = {"source": source, "runtime": runtime, "agent": agent_type}
    if selected:
        shown["task_ids"] = ", ".join(selected[:5]) + ("..." if len(selected) > 5 else "")
    shown |= {"all": all, "max_concurrent": max_concurrent}
    if agent_timeout is not None:
        shown["agent_timeout"] = f"{agent_timeout:g}s"
    if group_size > 1:
        shown["group_size"] = group_size
    flags = {"very_verbose": very_verbose, "verbose": verbose, "gateway": gateway}
    shown |= {name: "[bold green]True[/bold green]" for name, given in flags.items() if given}
    table = Table(title="Evaluation Settings", title_style="bold cyan", box=box.ROUNDED)
    table.add_column("Setting", style="yellow")
    table.add_column("Value", style="green")
    for name, value in shown.items():
        table.add_row(name, str(value))
    table.add_row("", "")
    table.add_row(f"[dim]{agent_type.value} config[/dim]", "")
    for name, value in agent_config.items():
        table.add_row(f"  {name}", str(value))
    hud_console.print(table)
    CLI.confirm_or_abort("Proceed?", yes=yes, default=True)

    single_run = len(rows) == 1 and group_size == 1
    if very_verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(name)s - %(message)s")
        logging.getLogger("hud.agents").setLevel(logging.DEBUG)
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        logging.getLogger("httpcore2").setLevel(logging.WARNING)
    elif verbose or single_run:
        logging.getLogger("hud.agents").setLevel(logging.INFO)
    if not single_run:
        hud_console.info(
            f"Running evaluation (max_concurrent: {max_concurrent}, group_size: {group_size})"
        )
    job_logger = logging.getLogger("hud.eval.job")
    job_logger.addHandler(logging.StreamHandler())
    job_logger.setLevel(logging.INFO)
    job_logger.propagate = False

    agent_instance = agent_type.cls(agent_type.cls.config_cls(**agent_config))
    started = time.monotonic()
    job = run_until_terminated(
        taskset.run(
            agent_instance,
            runtime=provider,
            group=group_size,
            max_concurrent=max_concurrent,
            agent_timeout=agent_timeout,
        )
    )
    elapsed = time.monotonic() - started
    _print_results(source, job, elapsed, hosted=runtime == Placement.HOSTED)

    graded = len(job.errors) < len(job.traces)
    task_id_by_slug = {row.slug: row.id for row in rows}
    result = {
        "job_id": job.id,
        "source": source,
        "run_count": len(job.traces),
        "mean_reward": job.reward if graded else None,
        "error_count": len(job.errors),
        "elapsed_seconds": elapsed,
        "runs": [
            {
                "task_id": task_id_by_slug[cast("str", trace.slug)],
                "slug": trace.slug,
                "reward": trace.reward,
                "is_error": trace.grade is None,
                "trace_error": trace.error if trace.is_error else None,
                "trace_id": trace.trace_id,
            }
            for trace in job.traces
        ],
    }
    return result if graded else Result(result)
