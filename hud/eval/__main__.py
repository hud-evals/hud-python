from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from hud.agents import RUNNABLE_AGENTS, AgentType
from hud.environment.task import HudTask
from hud.runtimes import DockerRuntime, HUDRuntime, ModalRuntime, SubprocessRuntime
from hud.telemetry import trace_dir
from hud.types.runtime import Runtime
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.platform import PlatformClient
from hud.utils.process import run_until_terminated

from .command import read_agent, report, select_tasks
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
    parser.add_argument(
        "agent",
        help=f"Model name (e.g. claude-sonnet-4-6) or agent type ({', '.join(RUNNABLE_AGENTS)}).",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run every task instead of only the first."
    )
    parser.add_argument(
        "--task-ids", default="", help="Comma-separated task slugs (or 0-based indices) to run."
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
        help="Agent config, or <agent>.KEY=VALUE for one agent only; the value is read as JSON "
        "when it parses (5, true, {...}), else as text (repeatable).",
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


def _provider(runtime: str, *, source: Path) -> Provider:
    match runtime:
        case "local":
            pass
        case "docker":
            return DockerRuntime()
        case "modal":
            return ModalRuntime()
        case "hud":
            PlatformClient.from_settings().require_key()
            deployed = functools.cache(HUDRuntime)
            return lambda task: deployed(cast("HudTask", task).env)(task)
        case _ if runtime.startswith("tcp://"):
            return Runtime(runtime)
        case _:
            raise ValueError(
                f"--runtime takes local, docker, modal, hud or a tcp:// url, got {runtime!r}"
            )

    directory = source if source.is_dir() else source.parent

    def provider(task: Task) -> AbstractAsyncContextManager[Runtime]:
        row = cast("HudTask", task)
        config = row.runtime_config
        if config is not None and (config.image is not None or config.compose is not None):
            return DockerRuntime()(row)
        live = row.environment is not None
        return SubprocessRuntime(source if live else directory, row.env)(row)

    return provider


def main() -> None:
    parser = _argument_parser()
    options = parser.parse_intermixed_args()
    source: str = options.source
    path = Path(source)
    if options.agent not in {*AgentType} and Path(options.agent).is_file():
        parser.error(f"name an agent to run {options.agent} with: a model or an agent type")
    if not path.exists():
        parser.error(
            f"no tasks file or directory at {source}. To run a platform taskset, export it to a "
            f"file first: hud sync tasks {shlex.quote(source)} --export tasks.json"
        )

    logging.basicConfig(format="%(message)s")
    if options.verbose:
        logging.getLogger("hud").setLevel(logging.DEBUG)
    else:
        logging.getLogger("hud.eval").setLevel(logging.INFO)
    with contextlib.redirect_stdout(sys.stderr):
        try:
            try:
                taskset = Taskset.from_file(source, HudTask)
            except (ImportError, RuntimeError) as exc:
                parser.exit(1, f"{parser.prog}: error: {exc}\n")
            resolved = read_agent(options.agent, options.config, model=options.model)
            if options.gateway:
                PlatformClient.from_settings().require_key()
                resolved.config["gateway"] = True
            agent = resolved.type.cls.load(resolved.config)
            task_ids = [item.strip() for item in options.task_ids.split(",") if item.strip()]
            taskset = select_tasks(taskset, task_ids, every=options.all)
            provider = _provider(options.runtime, source=path)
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
        except ValueError as exc:
            parser.error(str(exc))
        except HudAuthenticationError as exc:
            parser.exit(
                1,
                f"{exc}. Export it or start with `uv run --env-file .env`: this command reads no "
                ".env and no key saved with `hud set`.\n",
            )
        elapsed = time.monotonic() - started

    graded = len(job.traces) - len(job.errors)
    if options.json:
        document = report(job, taskset, source=source, elapsed=elapsed)
        sys.stdout.write(json.dumps(document, indent=2) + "\n")
    else:
        for trace in job.traces:
            outcome = "error" if trace.grade is None else f"{trace.grade.reward:.3f}"
            detail = f"  {trace.error}" if trace.is_error else ""
            sys.stdout.write(f"{outcome}  {trace.slug}  {trace.trace_id}{detail}\n")
        mean = f"{job.reward:.3f}" if graded else "none graded"
        sys.stdout.write(
            f"mean reward {mean}, {len(job.traces)} run(s), {len(job.errors)} error(s), "
            f"{elapsed:.1f}s\n"
        )
        if (directory := trace_dir()) is not None:
            sys.stdout.write(f"traces: {directory}\n")
    if not graded:
        sys.exit(1)


if __name__ == "__main__":
    main()
