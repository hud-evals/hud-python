from __future__ import annotations

import argparse
import contextlib
import functools
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

from hud.agents import RUNNABLE_AGENTS
from hud.runtimes import DockerRuntime, HUDRuntime, ModalRuntime, SubprocessRuntime
from hud.telemetry import trace_dir
from hud.types.runtime import Runtime
from hud.utils.exceptions import HudAuthenticationError, HudError
from hud.utils.platform import PlatformClient

from .command import load_agent, run_and_report, select_rows, show_logs, split_ids
from .taskset import Taskset

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from hud.environment.task import HudTask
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
    parser.add_argument(
        "agent",
        help=f"Model name (e.g. claude-sonnet-4-6) or agent type ({', '.join(RUNNABLE_AGENTS)}).",
    )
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
    parser.add_argument("-m", "--model", help="Model name.")
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="A setting of the agent; the value is read as JSON when it parses (5, true, {...}), "
        "else as text (repeatable).",
    )
    parser.add_argument(
        "-g", "--gateway", action="store_true", help="Route LLM API calls through HUD Gateway."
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


def _place(runtime: str, source: Path, task: Task) -> AbstractAsyncContextManager[Runtime]:
    row = cast("HudTask", task)
    if runtime == "hud":
        return HUDRuntime(row.env)(row)
    config = row.runtime_config
    if config is not None and (config.image is not None or config.compose is not None):
        return DockerRuntime()(row)
    if row.environment is None and source.is_file():
        source = source.parent
    return SubprocessRuntime(source, row.env)(row)


def _provider(runtime: str, source: Path) -> Provider:
    match runtime:
        case "local" | "hud":
            return functools.partial(_place, runtime, source)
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
    if options.agent not in RUNNABLE_AGENTS and Path(options.agent).exists():
        parser.error(f"name an agent to run {options.agent} with: a model or an agent type")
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
            if options.gateway or options.runtime == "hud":
                PlatformClient.from_settings().require_key()
            taskset = Taskset.from_file(source)
            rows = select_rows(taskset, options.task_ids, every=options.all)
            agent = load_agent(
                options.agent, options.config, model=options.model, gateway=options.gateway
            )
            evaluation = taskset.filter(row.slug for row in rows).run(
                agent,
                runtime=provider,
                group=options.group,
                max_concurrent=options.max_concurrent,
                agent_timeout=options.agent_timeout,
            )
            report = run_and_report(evaluation, rows, source=options.source)
    except ValueError as exc:
        parser.error(str(exc))
    except HudAuthenticationError as exc:
        parser.exit(
            1,
            f"{parser.prog}: error: {exc.message}. Export it or start with `uv run --env-file "
            ".env`: this command reads no .env and no key saved with `hud set`.\n",
        )
    except HudError as exc:
        parser.exit(1, f"{parser.prog}: error: {exc.message}\n")

    if options.json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(f"{report}\n")
        if (directory := trace_dir()) is not None:
            sys.stdout.write(f"traces: {directory}\n")
    if report.mean_reward is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
