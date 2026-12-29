from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

import typer
from pydantic import ConfigDict, with_config
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from typing_extensions import TypedDict

from hud.cli import (
    CLI,
    CliError,
    console,
    map_exception,
)
from hud.utils.exceptions import HudError, HudRequestError
from hud.utils.platform import Page, PlatformClient


@with_config(ConfigDict(extra="allow"))
class _Row(TypedDict):
    id: str


@with_config(ConfigDict(extra="allow"))
class _CancelledJob(TypedDict):
    job_id: str
    cancelled: int


@with_config(ConfigDict(extra="allow"))
class _AllCancelled(TypedDict):
    jobs_cancelled: int
    total_tasks_cancelled: int
    job_details: list[_CancelledJob]


@with_config(ConfigDict(extra="allow"))
class _TraceCancelled(TypedDict):
    status: str


@with_config(ConfigDict(extra="allow"))
class _JobCancelled(TypedDict):
    cancelled: int


jobs_app = CLI(
    name="jobs",
    help="List jobs, inspect their traces, and cancel rollouts.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@jobs_app.command(
    "list",
    help="""List recent jobs.

    [not dim]Examples:
        hud jobs list
        hud jobs list --json
        hud jobs list --quiet | xargs -n1 hud jobs get
        hud jobs list -n 50[/not dim]""",
)
async def list_command(
    *,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
        ),
    ] = False,
    limit: int = typer.Option(20, "--limit", "-n", help="Max rows to show"),
) -> Any:
    async with PlatformClient() as platform:
        items = (await platform.get("/jobs", Page[_Row], params={"limit": limit})).items
    if quiet:
        for job in items:
            typer.echo(job["id"])
        return items
    if not items:
        console.stdout.print("No jobs found.", style="yellow")
        return items

    console.stdout.print(Panel.fit(Text("Recent Jobs", style="bold cyan"), border_style="cyan"))
    table = Table()
    table.add_column("ID", style="blue", no_wrap=True)
    table.add_column("Name", style="cyan")
    table.add_column("Taskset", style="dim")
    table.add_column("Status", style="yellow")
    table.add_column("Created", style="dim")
    for job in items:
        table.add_row(
            job["id"],
            job.get("name") or "-",
            job.get("taskset_name") or "-",
            job.get("status") or "-",
            str(job.get("created_at") or ""),
        )
    console.stdout.print(table)
    console.stdout.print(f"\nView: {platform.settings.web_url}/jobs", style="dim")
    console.stdout.print("Tip: hud jobs get <id> to see traces for a specific job", style="dim")
    return items


@jobs_app.command(
    "get",
    help="""Show traces for a specific job.

    [not dim]Examples:
        hud jobs get <job-id>
        hud jobs get <job-id> --json
        hud jobs get <job-id> --quiet[/not dim]""",
)
async def get_command(
    job_id: str = typer.Argument(..., help="Job ID"),
    *,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet", "-q", help="Print one identifier per line, with no headers (for piping)."
        ),
    ] = False,
    limit: int = typer.Option(20, "--limit", "-n", help="Max rows to show"),
) -> Any:
    job_id = str(UUID(job_id))
    try:
        async with PlatformClient() as platform:
            path = f"/jobs/{job_id}/traces"
            items = (await platform.get(path, Page[_Row], params={"limit": limit})).items
    except HudRequestError as exc:
        raise CliError.from_http(exc, resource="Job", input={"job_id": job_id}) from exc
    if quiet:
        for trace in items:
            typer.echo(trace["id"])
        return items

    view = f"{platform.settings.web_url}/jobs/{job_id}"
    if not items:
        console.stdout.print("No traces found for this job.", style="yellow")
        console.stdout.print(f"View: {view}", style="dim")
        return items

    console.stdout.print(
        Panel.fit(
            Text.assemble(("Job Traces", "bold cyan"), " ", (job_id, "dim")), border_style="cyan"
        )
    )
    table = Table()
    table.add_column("Trace ID", style="blue", no_wrap=True)
    table.add_column("Status", style="yellow")
    table.add_column("Reward", style="green", justify="right")
    table.add_column("Started", style="dim")
    table.add_column("Error", style="red")
    for tr in items:
        reward = tr.get("reward")
        table.add_row(
            tr["id"],
            tr.get("status") or "-",
            f"{reward:.3f}" if reward is not None else "-",
            str(tr.get("start_time") or tr.get("created_at") or ""),
            (tr.get("error") or "")[:40],
        )
    console.stdout.print(table)
    console.stdout.print(f"\nView: {view}", style="dim")
    console.stdout.print("Tip: hud trace get <trace_id> to inspect a specific rollout", style="dim")
    return items


@jobs_app.command(
    "cancel",
    help="""Cancel remote rollouts for a job, a trace, or every active job.

    [not dim]Examples:
        hud jobs cancel <job-id>
        hud jobs cancel <job-id> --trace-id <trace-id> --yes --json
        hud jobs cancel --all --yes
        hud jobs cancel <job-id> --dry-run --json[/not dim]""",
)
async def cancel_job_command(
    job_id: str | None = typer.Argument(
        None, help="Job ID to cancel. Omit to cancel all active jobs with --all."
    ),
    trace_id: str | None = typer.Option(
        None, "--trace-id", "-t", help="Specific trace ID within the job to cancel."
    ),
    *,
    all_jobs: Annotated[
        bool, typer.Option("--all", "-a", help="Cancel every active job on your account.")
    ] = False,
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
) -> Any:
    if not job_id and not all_jobs:
        raise CliError(
            error="usage",
            message="Provide a job_id or use --all to cancel all active jobs.",
            suggestion="hud jobs cancel <job-id>   or   hud jobs cancel --all --yes",
        )
    if job_id and all_jobs:
        raise CliError(
            error="usage",
            message="Cannot specify both job_id and --all.",
            input={"job_id": job_id, "all": all_jobs},
            suggestion="Pass either a job id or --all, not both.",
        )

    action = "cancel_all" if all_jobs else "cancel_trace" if trace_id else "cancel_job"
    if dry_run:
        console.info(f"--dry-run: would {action.replace('_', ' ')}")
        if job_id:
            console.info(f"  job_id: {job_id}")
        if trace_id:
            console.info(f"  trace_id: {trace_id}")
        return {
            "dry_run": True,
            "action": action,
            "job_id": job_id,
            "trace_id": trace_id,
            "all": all_jobs,
        }

    async with PlatformClient() as platform:
        try:
            if all_jobs:
                console.confirm_or_abort(
                    "This will cancel ALL your active jobs. Continue?", yes=yes, default=False
                )
                console.info("Cancelling all active jobs...")
                result = await platform.post("/rollouts/cancel_user_jobs", _AllCancelled, json={})
                jobs_cancelled = result["jobs_cancelled"]
                if jobs_cancelled == 0:
                    console.info("No active jobs found.")
                else:
                    console.success(
                        f"Cancelled {jobs_cancelled} job(s), "
                        f"{result['total_tasks_cancelled']} task(s) total."
                    )
                    for job in result["job_details"]:
                        console.info(f"  • {job['job_id']}: {job['cancelled']} tasks cancelled")
            elif trace_id:
                console.confirm_or_abort(
                    f"Cancel trace {trace_id} in job {job_id}?", yes=yes, default=False
                )
                console.info(f"Cancelling trace {trace_id} in job {job_id}...")
                result = await platform.post(
                    "/rollouts/cancel",
                    _TraceCancelled,
                    json={"job_id": job_id, "trace_id": trace_id},
                )
                if result["status"] == "accepted":
                    console.success("Task cancellation requested.")
                else:
                    console.warning("Task not found or already finished.")
            else:
                console.confirm_or_abort(
                    f"Cancel all tasks in job {job_id}?", yes=yes, default=False
                )
                console.info(f"Cancelling job {job_id}...")
                result = await platform.post(
                    "/rollouts/cancel_job", _JobCancelled, json={"job_id": job_id}
                )
                cancelled = result["cancelled"]
                if cancelled == 0:
                    console.warning(f"No active tasks found for job {job_id}")
                else:
                    console.success(f"Cancellation requested for {cancelled} task(s).")
        except HudError as exc:
            raise map_exception(exc, input={"job_id": job_id, "trace_id": trace_id}) from exc
    return {"action": action, "job_id": job_id, "trace_id": trace_id, **result}
