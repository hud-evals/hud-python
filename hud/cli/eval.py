from __future__ import annotations

import json
import logging
import time
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, assert_never, cast

import typer
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, UrlConstraints
from rich import box
from rich.table import Table

from hud.agents import AgentType
from hud.cli import CLI, CliError, Result, parse_key_value
from hud.cli.tasksets import hud_rows
from hud.eval.taskset import Taskset
from hud.runtime.docker import DockerRuntime
from hud.runtime.hosted import HostedRuntime
from hud.runtime.hud import HUDRuntime
from hud.runtime.local import SubprocessRuntime
from hud.runtime.modal import ModalRuntime
from hud.telemetry import trace_dir
from hud.types.runtime import Runtime
from hud.types.trace import TextContent
from hud.utils.gateway import list_gateway_models, resolve_gateway_model
from hud.utils.hud_console import HUDConsole
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

if TYPE_CHECKING:
    from hud.environment.task import HudTask
    from hud.types.runtime import Provider
    from hud.types.trace import Trace
    from hud.utils.gateway import GatewayModelInfo

hud_console = HUDConsole()


_RUNNABLE_AGENTS = tuple(agent for agent in AgentType if agent is not AgentType.GEMINI)


class Placement(StrEnum):
    LOCAL = "local"
    HUD = "hud"
    HOSTED = "hosted"
    DOCKER = "docker"
    MODAL = "modal"


TcpUrl = Annotated[AnyUrl, UrlConstraints(allowed_schemes=["tcp"])]


def _prompt_cell(trace: Trace) -> str:
    user = next((step for step in trace.steps if step.source == "user"), None)
    if user is None:
        return ""
    return " ".join(
        message.content.text
        if isinstance(message.content, TextContent)
        else f"[{message.content.type}]"
        for message in user.messages
    )


class EvalConfig(BaseModel):
    """The run settings, plus per-agent config sections keyed by agent type."""

    model_config = ConfigDict(extra="forbid")

    source: str | None = None
    agent_type: AgentType | None = None
    model: str | None = None
    task_ids: list[str] | None = None
    all: bool = False
    max_concurrent: int = 30
    verbose: bool = False
    very_verbose: bool = False
    group_size: int = 1
    gateway: bool = False
    runtime: Placement | TcpUrl | None = None
    agent_config: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def merge(self, overrides: dict[str, Any]) -> EvalConfig:
        """Layer ``overrides`` on this config; agent sections merge one level deep."""
        data = self.model_dump()
        for name, params in overrides.get("agent_config", {}).items():
            data["agent_config"][name] = {**data["agent_config"].get(name, {}), **params}
        return self.model_validate(
            {**data, **{k: v for k, v in overrides.items() if k != "agent_config"}}
        )


def _taskset(source: str, config: EvalConfig) -> tuple[Taskset, list[HudTask]]:
    if Path(source).exists():
        hud_console.info(f"Loading tasks from: {source}")
        taskset = Taskset.from_file(source)
    else:
        hud_console.info(f"Loading platform taskset: {source}")
        taskset = Taskset.from_api(source)
    if not taskset:
        raise ValueError(
            f"No runnable Tasks found in {source}. Define a `hud.Environment` with "
            "`@env.template` and expose Tasks (for example, `t = my_task(arg=...)`)."
        )
    rows = hud_rows(taskset)
    if config.task_ids:
        wanted = set(config.task_ids)
        rows = [
            row
            for index, row in enumerate(rows)
            if row.slug in wanted or row.id in wanted or str(index) in wanted
        ]
        if not rows:
            raise ValueError(f"No tasks matching: {', '.join(config.task_ids)}")
        hud_console.info(f"Filtered to {len(rows)} task(s)")
    elif not config.all:
        total = len(rows)
        rows = rows[:1]
        if total > 1:
            hud_console.warning(
                f"Running only 1 of {total} tasks (the first). "
                f"Add --all to run all {total}, or --task-ids to pick specific ones."
            )
    hud_console.info(f"Loaded {len(rows)} task(s)")
    return taskset.filter(row.slug for row in rows), rows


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
    all: bool = typer.Option(False, "--all", help="Run every task instead of only the first."),
    model: str | None = typer.Option(None, "--model", "-m", help="Model name"),
    config: list[str] | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Agent config: key=value for the selected agent, or <agent>.key=value for one agent "
        "(claude.max_tokens=32768); the value read as JSON when it parses (5, true, {...}), "
        "else as text",
    ),
    max_concurrent: int | None = typer.Option(
        None, "--max-concurrent", help="Max concurrent tasks"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    very_verbose: bool = typer.Option(False, "--very-verbose", "-vv", help="Debug logs"),
    group_size: int | None = typer.Option(None, "--group", help="Runs per task"),
    task_ids: str | None = typer.Option(
        None,
        "--task-ids",
        help="Comma-separated task slugs (or 0-based indices) to run",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompts (required in non-interactive terminals).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the planned action without making changes."
    ),
    gateway: bool = typer.Option(
        False, "--gateway", "-g", help="Route LLM API calls through HUD Gateway"
    ),
    runtime: str | None = typer.Option(
        None,
        "--runtime",
        help="Placement: local (subprocess/Docker per row), hud (runtime tunnel), hosted (whole "
        "rollout on the platform), docker, modal, or a tcp:// url. "
        "Default: local for a tasks file; hosted for a platform taskset.",
    ),
) -> dict[str, Any] | Result:
    hud_console.info("Initializing evaluation...")
    cfg = EvalConfig()

    overrides: dict[str, Any] = {
        key: value
        for key, value in {
            "source": source,
            "model": model,
            "max_concurrent": max_concurrent,
            "group_size": group_size,
            "runtime": runtime,
        }.items()
        if value is not None
    }
    overrides.update(
        {
            key: True
            for key, value in {
                "all": all,
                "verbose": verbose,
                "very_verbose": very_verbose,
                "gateway": gateway,
            }.items()
            if value
        }
    )
    if agent in {member.value for member in AgentType}:
        overrides["agent_type"] = AgentType(agent)
    elif agent is not None:
        entry = resolve_gateway_model(agent)
        overrides["agent_type"] = AgentType(entry.sdk_agent_type)
        overrides.setdefault("model", entry.model_name)
    if task_ids is not None:
        overrides["task_ids"] = [t.strip() for t in task_ids.split(",") if t.strip()]
    if config:
        selected = overrides.get("agent_type", cfg.agent_type)
        sections: dict[str, dict[str, Any]] = {}
        for item in config:
            parsed = parse_key_value(item)
            if parsed is None:
                raise ValueError(f"--config expects key=value, got {item!r}")
            key, value = parsed
            section, sep, param = key.partition(".")
            if not sep:
                if selected is None:
                    raise ValueError(
                        f"--config {key}=... needs an agent; pass one or write <agent>.{key}=..."
                    )
                section, param = selected.value, key
            try:
                parsed_value = json.loads(value)
            except json.JSONDecodeError:
                parsed_value = value
            sections.setdefault(AgentType(section).value, {})[param] = parsed_value
        overrides["agent_config"] = sections
    cfg = cfg.merge(overrides)

    if dry_run:
        agent_type = cfg.agent_type
        if cfg.source is None:
            raise CliError(
                "usage", "Dry-run requires an explicit task source (or a configured default)."
            )
        planned = cfg.runtime or (
            Placement.LOCAL if Path(cfg.source).exists() else Placement.HOSTED
        )
        _, planned_rows = _taskset(cfg.source, cfg)
        rows = [{"slug": row.slug, "id": row.id, "args": row.args} for row in planned_rows]
        for row in rows:
            args = f" {json.dumps(row['args'])}" if row["args"] else ""
            typer.echo(f"{row['slug']}\t{row['id']}{args}")
        hud_console.info("--dry-run: no evaluation started")
        return {
            "dry_run": True,
            "action": "eval",
            "source": cfg.source,
            "tasks": rows,
            "agent": agent_type.value if agent_type is not None else None,
            "model": cfg.model
            or (cfg.agent_config.get(agent_type.value, {}).get("model") if agent_type else None),
            "runtime": planned,
            "remote": planned is Placement.HOSTED,
            "all": cfg.all,
            "max_concurrent": cfg.max_concurrent,
            "group_size": cfg.group_size,
            "task_ids": cfg.task_ids,
        }

    if cfg.source is None:
        names = sorted(
            path.name
            for path in Path.cwd().iterdir()
            if path.suffix in (".json", ".jsonl") and not path.name.startswith(".")
        )
        if not names:
            raise FileNotFoundError("No task JSON or JSONL files found in current directory")
        chosen = names[0] if len(names) == 1 else hud_console.select("Select a tasks file", names)
        cfg = cfg.merge({"source": chosen})
        hud_console.success(f"Selected: {cfg.source}")

    if cfg.agent_type is None:
        picked_type = AgentType(
            hud_console.select(
                "Select an agent:",
                choices=[agent.value for agent in _RUNNABLE_AGENTS],
                default=0,
            )
        )
        picked: dict[str, Any] = {"agent_type": picked_type}
        if picked_type.calls_model and PlatformClient.from_settings().api_key:
            models = sorted(
                (
                    catalog_model
                    for catalog_model in list_gateway_models()
                    if catalog_model.sdk_agent_type == picked_type.value
                    and catalog_model.deprecated_at is None
                    and catalog_model.model_name
                ),
                key=lambda catalog_model: catalog_model.recency,
                reverse=True,
            )
            if not models:
                raise ValueError(f"The model catalog has no {picked_type.value} models.")
            picked_model = cast(
                "GatewayModelInfo",
                hud_console.select(
                    "Select a model:",
                    choices=[
                        {"name": f"{m.name or m.model_name} ({m.model_name})", "value": m}
                        for m in models
                    ],
                    default=0,
                ),
            )
            picked["model"] = picked_model.model_name
            if picked_model.name:
                picked["agent_config"] = {picked_type.value: {"model_name": picked_model.name}}
        elif picked_type.calls_model:
            hud_console.info(
                f"Using the {picked_type.value} agent's default model "
                f"({picked_type.config_cls().model}); set HUD_API_KEY to pick from the catalog."
            )
        cfg = cfg.merge(picked)

    agent_type, source = cfg.agent_type, cfg.source
    assert agent_type is not None and source is not None
    if cfg.runtime is None:
        is_file = Path(source).exists()
        cfg = cfg.merge({"runtime": Placement.LOCAL if is_file else Placement.HOSTED})
    assert cfg.runtime is not None

    if cfg.gateway or cfg.runtime in (Placement.HUD, Placement.HOSTED):
        PlatformClient.from_settings()

    taskset, rows = _taskset(source, cfg)

    placed = [
        *rows,
        *(
            row.verifier
            for row in rows
            if row.verifier is not None and row.verifier.runtime_config is not None
        ),
    ]
    by_row: dict[int, Provider] = {}
    placement: Provider | HostedRuntime
    match cfg.runtime:
        case AnyUrl():
            placement = Runtime(str(cfg.runtime))
        case Placement.LOCAL:
            source_path = Path(source).resolve()
            beside = source_path if source_path.is_dir() else source_path.parent
            docker = DockerRuntime()
            spawners: dict[tuple[bool, str], SubprocessRuntime] = {}
            for row in placed:
                row_config = row.runtime_config
                if row_config is not None and (
                    row_config.image is not None or row_config.compose is not None
                ):
                    by_row[id(row)] = docker
                    continue
                if not source_path.exists():
                    raise ValueError(
                        f"{source} is a platform taskset, so there is no env source to spawn "
                        "locally. Run it with --runtime hosted, --runtime hud, or "
                        "--runtime tcp://host:port."
                    )
                live = row.environment is not None
                by_row[id(row)] = spawners.setdefault(
                    (live, row.env), SubprocessRuntime(source_path if live else beside, row.env)
                )
            placement = lambda task: by_row[id(task)](task)
        case Placement.HUD:
            deployed = {row.env: HUDRuntime(row.env) for row in placed}
            by_row.update({id(row): deployed[row.env] for row in placed})
            placement = lambda task: by_row[id(task)](task)
        case Placement.HOSTED:
            placement = HostedRuntime()
        case Placement.DOCKER:
            placement = DockerRuntime()
        case Placement.MODAL:
            placement = ModalRuntime()
        case _:
            assert_never(cfg.runtime)

    agent_kwargs = dict(cfg.agent_config.get(agent_type.value, {}))
    if cfg.model:
        agent_kwargs["model"] = cfg.model
    if cfg.gateway:
        agent_kwargs["gateway"] = True

    table = Table(title="Evaluation Settings", title_style="bold cyan", box=box.ROUNDED)
    table.add_column("Setting", style="yellow")
    table.add_column("Value", style="green")
    table.add_row("source", cfg.source)
    table.add_row("runtime", str(cfg.runtime))
    table.add_row("agent", agent_type.value)
    if cfg.task_ids:
        shown = ", ".join(cfg.task_ids[:5])
        table.add_row("task_ids", shown + ("..." if len(cfg.task_ids) > 5 else ""))
    table.add_row("all", str(cfg.all))
    table.add_row("max_concurrent", str(cfg.max_concurrent))
    if cfg.group_size > 1:
        table.add_row("group_size", str(cfg.group_size))
    for flag in ("very_verbose", "verbose", "gateway"):
        if getattr(cfg, flag):
            table.add_row(flag, "[bold green]True[/bold green]")
    table.add_row("", "")
    table.add_row(f"[dim]{agent_type.value} config[/dim]", "")
    for name, value in agent_kwargs.items():
        table.add_row(f"  {name}", str(value))
    hud_console.print(table)
    CLI.confirm_or_abort("Proceed?", yes=yes, default=True)

    single_run = len(taskset) == 1 and cfg.group_size == 1
    if cfg.very_verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(name)s - %(message)s")
        logging.getLogger("hud.agents").setLevel(logging.DEBUG)
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        logging.getLogger("httpcore2").setLevel(logging.WARNING)
    elif cfg.verbose or single_run:
        logging.getLogger("hud.agents").setLevel(logging.INFO)
    if not single_run:
        hud_console.info(
            f"Running evaluation (max_concurrent: {cfg.max_concurrent}, "
            f"group_size: {cfg.group_size})"
        )

    agent_instance = agent_type.cls.load(agent_kwargs)

    job_logger = logging.getLogger("hud.eval.job")
    previous_level, previous_propagate = job_logger.level, job_logger.propagate
    handler = logging.StreamHandler()
    job_logger.addHandler(handler)
    job_logger.setLevel(logging.INFO)
    job_logger.propagate = False
    started = time.monotonic()
    try:
        job = run_until_terminated(
            taskset.run(
                agent_instance,
                runtime=placement,
                group=cfg.group_size,
                max_concurrent=cfg.max_concurrent,
            )
        )
    finally:
        job_logger.removeHandler(handler)
        handler.close()
        job_logger.setLevel(previous_level)
        job_logger.propagate = previous_propagate
    elapsed = time.monotonic() - started
    task_id_by_slug = {row.slug: row.id for row in rows}

    errors = set(map(id, job.errors))
    graded = len(errors) < len(job.traces)
    if job.traces:
        hud_console.print(f"\n[bold]'{cfg.source}' Results[/bold]")
        hud_console.print(f"  [dim]Runs:[/dim] {len(job.traces)}")
        hud_console.print(f"  [dim]Time:[/dim] {elapsed:.1f}s")
        if graded:
            hud_console.print(f"  [dim]Mean reward:[/dim] [green]{job.reward:.3f}[/green]")
        else:
            hud_console.print("  [dim]Mean reward:[/dim] [red]no graded traces[/red]")
        if errors:
            hud_console.print(f"  [dim]Errors:[/dim] [red]{len(errors)}[/red]")
        failed_mid_run = sum(trace.is_error and not trace.grade.is_error for trace in job.traces)
        if failed_mid_run:
            hud_console.print(
                f"  [dim]Failed mid-run, graded:[/dim] [yellow]{failed_mid_run}[/yellow]"
            )
        if not isinstance(placement, HostedRuntime) and (local := trace_dir()) is not None:
            hud_console.print(f"  [dim]Local traces:[/dim] {local}")
        if len(job.traces) <= 50:
            details = Table(title="Details", show_header=True, header_style="bold")
            details.add_column("#", style="dim", justify="right", width=4)
            details.add_column("Prompt", style="dim", max_width=35)
            details.add_column("Answer", style="dim", max_width=35)
            details.add_column("Reward", justify="right", style="green", width=8)
            for index, trace in enumerate(job.traces):
                cells = []
                for text in (_prompt_cell(trace), trace.content):
                    flat = str(text).replace("\n", " ").strip() if text else ""
                    cells.append((flat[:33] + ".." if len(flat) > 35 else flat) or "—")
                details.add_row(
                    str(index),
                    *cells,
                    "[red]error[/red]" if id(trace) in errors else f"{trace.reward:.3f}",
                )
            hud_console.print(details)
        hud_console.print()

    runs = []
    for trace in job.traces:
        assert trace.slug is not None
        runs.append(
            {
                "task_id": task_id_by_slug[trace.slug],
                "slug": trace.slug,
                "reward": trace.reward,
                "is_error": id(trace) in errors,
                "trace_error": trace.error if trace.is_error else None,
                "trace_id": trace.trace_id,
            }
        )
    result = {
        "job_id": job.id,
        "source": cfg.source,
        "run_count": len(job.traces),
        "mean_reward": job.reward if graded else 0.0,
        "error_count": len(errors),
        "elapsed_seconds": elapsed,
        "runs": runs,
    }
    return result if graded else Result(result)
