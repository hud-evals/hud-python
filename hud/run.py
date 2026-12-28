from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel, computed_field

from hud.agents import AGENTS
from hud.environment.task import HudTask
from hud.eval.taskset import Taskset
from hud.runtimes import DockerRuntime, HUDRuntime, ModalRuntime, SubprocessRuntime
from hud.telemetry import trace_dir
from hud.types.runtime import Runtime
from hud.utils.arguments import key_values
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from contextlib import AbstractAsyncContextManager

    from pydantic import JsonValue

    from hud.types.runtime import Provider
    from hud.types.task import Task

logger = logging.getLogger("hud.run")

CONFIG_HELP = (
    "A setting of the agent, as key=value (reasoning_effort=high, gateway=true); the value is "
    "read as JSON when it parses (5, true, {...}), else as text"
)


def show_logs(*, verbose: bool) -> None:
    """Write an evaluation's progress to stderr, or everything ``hud`` logs."""
    logging.basicConfig(format="%(message)s")
    if verbose:
        logging.getLogger("hud").setLevel(logging.DEBUG)
    else:
        logging.getLogger("hud.eval").setLevel(logging.INFO)


def agent_settings(pairs: Iterable[str], *, model: str | None) -> dict[str, JsonValue]:
    """``--model`` and the ``--config`` values, each read as JSON when it parses, else as text."""
    settings: dict[str, JsonValue] = {"model": model} if model else {}
    for key, text in key_values(pairs, option="--config"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        if settings.setdefault(key, value) != value:
            raise ValueError(f"{key} is given two different values")
    return settings


def split_ids(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def select_rows(
    taskset: Taskset[HudTask], task_ids: Collection[str], *, every: bool
) -> Taskset[HudTask]:
    """The rows ``task_ids`` names by slug, id or index, else the first, or ``every`` one."""
    if not taskset:
        raise ValueError(f"No tasks in {taskset.name}")
    if task_ids:
        names = {row.slug: {row.slug, row.id, str(index)} for index, row in enumerate(taskset)}
        if unmatched := set(task_ids).difference(*names.values()):
            raise ValueError(f"No tasks matching: {', '.join(sorted(unmatched))}")
        return taskset.filter(slug for slug, own in names.items() if not own.isdisjoint(task_ids))
    if every or len(taskset) == 1:
        return taskset
    logger.warning(
        "Running only the first of %d tasks. Add --all or --task-ids to run others.", len(taskset)
    )
    return taskset.filter([next(iter(taskset)).slug])


class RunReport(BaseModel):
    """How one run ended, as ``--json`` writes it."""

    task_id: str
    slug: str
    trace_id: str | None
    reward: float | None
    trace_error: str | None

    @computed_field
    @property
    def is_error(self) -> bool:
        return self.reward is None


class JobReport(BaseModel):
    """How a job ended: ``--json`` writes its fields, and its text is a line for each run."""

    job_id: str
    source: str
    elapsed_seconds: float
    runs: list[RunReport]

    @computed_field
    @property
    def run_count(self) -> int:
        return len(self.runs)

    @computed_field
    @property
    def error_count(self) -> int:
        return sum(run.is_error for run in self.runs)

    @computed_field
    @property
    def mean_reward(self) -> float | None:
        rewards = [run.reward for run in self.runs if run.reward is not None]
        return sum(rewards) / len(rewards) if rewards else None

    def __str__(self) -> str:
        lines: list[str] = []
        for run in self.runs:
            score = "error" if run.reward is None else f"{run.reward:.3f}"
            lines.append("  ".join(filter(None, (score, run.slug, run.trace_id, run.trace_error))))
        mean = "none graded" if self.mean_reward is None else f"{self.mean_reward:.3f}"
        lines.append(
            f"mean reward {mean}, {self.run_count} run(s), {self.error_count} error(s), "
            f"{self.elapsed_seconds:.1f}s"
        )
        return "\n".join(lines)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hud.run",
        description="Run an agent over a tasks file on this machine. Keys and settings come from "
        "the process environment, as with `uv run --env-file .env`.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=".",
        help="Tasks file (.py, .json, .jsonl) or directory (default: the current directory).",
    )
    parser.add_argument("agent", choices=AGENTS, help="The agent to run.")
    parser.add_argument(
        "--all", action="store_true", help="Run every task instead of only the first."
    )
    parser.add_argument(
        "--task-ids",
        type=split_ids,
        default=[],
        help="Comma-separated task slugs (or 0-based indices) to run.",
    )
    parser.add_argument(
        "--runtime",
        default="local",
        help="Placement: local (a subprocess or container per row; the default), docker, modal, "
        "hud (runtime tunnel to the deployed environment) or a tcp:// url.",
    )
    parser.add_argument("-m", "--model", help="The model the agent runs.")
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=CONFIG_HELP,
    )
    parser.add_argument("--group", type=int, default=1, help="Runs per task.")
    parser.add_argument("--max-concurrent", type=int, default=30, help="Max concurrent tasks.")
    parser.add_argument(
        "--agent-timeout",
        type=float,
        help="Seconds the agent gets on a task that sets no timeout.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed logs.")
    parser.add_argument("--json", action="store_true", help="Write the results to stdout as JSON.")
    return parser


def _provider(runtime: str, source: Path) -> Provider:
    def place(task: Task) -> AbstractAsyncContextManager[Runtime]:
        row = cast("HudTask", task)
        config = row.runtime_config
        if config is not None and (config.image is not None or config.compose is not None):
            return DockerRuntime()(row)
        beside = row.environment is None and source.is_file()
        return SubprocessRuntime(source.parent if beside else source, row.env)(row)

    match runtime:
        case "local":
            return place
        case "hud":
            return lambda task: HUDRuntime(cast("HudTask", task).env)(task)
        case "docker":
            return DockerRuntime()
        case "modal":
            return ModalRuntime()
        case _ if runtime.startswith("tcp://"):
            return Runtime(runtime)
        case _:
            raise ValueError(
                f"--runtime takes local, docker, modal, hud or a tcp:// url, got {runtime!r}"
            )


def main() -> None:
    parser = _argument_parser()
    options = parser.parse_intermixed_args()
    source = Path(options.source)
    if not source.exists():
        parser.error(
            f"no tasks file or directory at {source}. To run a platform taskset, export it to a "
            f"file first: hud sync tasks {shlex.quote(options.source)} --export tasks.json"
        )

    show_logs(verbose=options.verbose)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            provider = _provider(options.runtime, source)
            taskset = select_rows(
                Taskset.from_file(source, HudTask), options.task_ids, every=options.all
            )
            kind = AGENTS[options.agent]
            settings = agent_settings(options.config, model=options.model)
            if options.runtime == "hud" or settings.get("gateway"):
                PlatformClient.from_settings().require_key()
            agent = kind(kind.config_cls.model_validate(settings))
            started = time.monotonic()
            job = run_until_terminated(
                taskset.run(
                    agent,
                    runtime=provider,
                    group=options.group,
                    max_concurrent=options.max_concurrent,
                    agent_timeout=options.agent_timeout,
                )
            )
            seconds = time.monotonic() - started
    except ValueError as exc:
        parser.error(str(exc))
    except HudAuthenticationError as exc:
        parser.exit(
            1,
            f"{parser.prog}: error: {exc.message}. Export it or start with `uv run --env-file "
            ".env`: this command reads no .env and no key saved with `hud set`.\n",
        )

    report = JobReport(
        job_id=job.id,
        source=options.source,
        elapsed_seconds=seconds,
        runs=[
            RunReport(
                task_id=taskset[slug].id,
                slug=slug,
                trace_id=trace.trace_id,
                reward=trace.reward,
                trace_error=trace.error if trace.is_error else None,
            )
            for slug, traces in job.results.items()
            for trace in traces
        ],
    )
    if options.json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(f"{report}\n")
        if (directory := trace_dir()) is not None:
            sys.stdout.write(f"traces: {directory}\n")
    if report.error_count == report.run_count:
        sys.exit(1)


if __name__ == "__main__":
    main()
