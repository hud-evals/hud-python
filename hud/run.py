from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hud.agents import AGENTS
from hud.command import read_settings, select_tasks
from hud.environment.task import HudTask
from hud.eval.taskset import Taskset
from hud.runtimes import DockerRuntime, ModalRuntime, SubprocessRuntime
from hud.telemetry import trace_dir
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.platform import PlatformSettings
from hud.utils.process import run_until_terminated

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.eval.job import Job
    from hud.types.runtime import Provider, Runtime, RuntimeConfig


def _provider(runtime: str, source: Path) -> Provider | None:
    def beside_the_tasks(
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        if config is not None and (config.image is not None or config.compose is not None):
            return DockerRuntime()(name, config, ports=ports, nested=nested)
        file = source if source.suffix == ".py" else source.with_name("env.py")
        return SubprocessRuntime(file)(name, config, ports=ports, nested=nested)

    match runtime:
        case "local":
            return beside_the_tasks
        case "docker":
            return DockerRuntime()
        case "modal":
            return ModalRuntime()
        case _ if runtime == "hud" or runtime.startswith("tcp://"):
            return None
        case _:
            raise ValueError(
                f"--runtime takes local, docker, modal, hud or a tcp:// url, got {runtime!r}"
            )


def _results(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "run_count": len(job.traces),
        "error_count": len(job.errors),
        "mean_reward": job.reward if len(job.errors) < len(job.traces) else None,
        "runs": [
            {
                "slug": trace.slug,
                "trace_id": trace.trace_id,
                "reward": trace.reward,
                "is_error": trace.grade is None,
                "trace_error": trace.error if trace.is_error else None,
            }
            for trace in job.traces
        ],
    }


def _results_text(job: Job) -> str:
    lines: list[str] = []
    for trace in job.traces:
        score = "error" if trace.grade is None else f"{trace.grade.reward:.3f}"
        error = trace.error if trace.is_error else None
        lines.append("  ".join(filter(None, (score, trace.slug, trace.trace_id, error))))
    graded = len(job.traces) - len(job.errors)
    mean = f"mean reward {job.reward:.3f}" if graded else "none graded"
    return "\n".join([*lines, f"{mean}, {len(job.traces)} run(s), {len(job.errors)} error(s)"])


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hud.run",
        description="Run an agent over a tasks file on this machine. Settings come from the "
        "process environment, as with `uv run --env-file .env`.",
    )
    add = parser.add_argument
    add(
        "source",
        nargs="?",
        default="tasks.py",
        help="Tasks file: .py, .json or .jsonl (default: tasks.py).",
    )
    add("agent", choices=AGENTS, help="The agent to run.")
    add("--all", action="store_true", help="Run every task instead of only the first.")
    add("--task-ids", help="Comma-separated task slugs (or 0-based indices) to run.")
    add(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Agent setting, such as gateway=true; the value may be JSON (repeatable).",
    )
    add("-m", "--model", help="The model the agent runs.")
    add("--agent-timeout", type=float, help="Agent time limit in seconds, for tasks that set none.")
    add("--group", type=int, default=1, help="Runs per task.")
    add("--max-concurrent", type=int, default=30, help="Runs at once.")
    add(
        "--runtime",
        default="local",
        help="Where environments run: local (the default), docker, modal, hud or a tcp:// url.",
    )
    add("-v", "--verbose", action="store_true", help="Show detailed logs.")
    add("--json", action="store_true", help="Write the results to stdout as JSON.")
    options = parser.parse_intermixed_args()

    logging.basicConfig(format="%(message)s")
    if options.verbose:
        logging.getLogger("hud").setLevel(logging.DEBUG)
    else:
        logging.getLogger("hud.eval").setLevel(logging.INFO)
    source = Path(options.source)
    if not source.exists():
        parser.error(
            f"no tasks file at {source}. To run a platform taskset, export it to a "
            f"file first: hud sync tasks {shlex.quote(options.source)} --export tasks.json"
        )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            taskset = select_tasks(
                Taskset.from_file(source, HudTask), options.task_ids, all=options.all
            )
            kind = AGENTS[options.agent]
            settings = read_settings(options.config, options.model)
            agent = kind(kind.config_cls.model_validate(settings))
            provider = _provider(options.runtime, source)
            if provider is None:
                rows = [row.at(options.runtime) for row in taskset]
                taskset = Taskset(taskset.name, rows, taskset_id=taskset.taskset_id)
            if options.runtime == "hud":
                PlatformSettings().require_key()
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
            f"{parser.prog}: error: {exc.message}. Export it or start with `uv run --env-file "
            ".env`: this command reads no .env and no key saved with `hud set`.\n",
        )

    if options.json:
        sys.stdout.write(json.dumps(_results(job), indent=2) + "\n")
    else:
        sys.stdout.write(_results_text(job) + "\n")
        if (directory := trace_dir()) is not None:
            sys.stdout.write(f"traces: {directory}\n")
    if len(job.errors) == len(job.traces):
        sys.exit(1)


if __name__ == "__main__":
    main()
