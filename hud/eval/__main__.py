from __future__ import annotations

import argparse
import contextlib
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from hud.agents import AGENTS
from hud.environment.task import HudTask
from hud.runtimes import DockerRuntime, HUDRuntime, ModalRuntime, SubprocessRuntime
from hud.telemetry import trace_dir
from hud.types.runtime import Runtime
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

from .command import (
    CONFIG_HELP,
    JobReport,
    RunReport,
    agent_settings,
    select_rows,
    show_logs,
    split_ids,
)
from .taskset import Taskset

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Provider
    from hud.types.task import Task


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hud.eval",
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
