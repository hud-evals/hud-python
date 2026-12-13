from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from fastmcp import FastMCP

from hud import Environment, Job, Task, Taskset
from hud.agents.base import Agent
from hud.agents.types import AgentConfig
from hud.capabilities import MCPClient
from hud.eval.run import rollout
from hud.runtime import LocalRuntime, Runtime
from hud.telemetry import flush
from hud.telemetry.context import set_trace_context
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.asgi import mcp_server
from tests.fixtures.environments import checked
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from hud import Run
    from hud.utils.serialization import JsonObject
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices, Request

JOB_ENTER = "/v2/trace/job/{id}/enter"
TRACE_ENTER = "/v2/trace/{id}/enter"
TRACE_EXIT = "/v2/trace/{id}/exit"


async def test_a_taskset_reports_one_job_and_enters_each_rollout_under_it(
    reporting: FakeServices, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="hud.eval.job")
    rows = [Task(env="checked", id="check", args={"n": n}) for n in (1, 2)]

    class Sampling(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"

    agent = Sampling(AgentConfig(model="claude-test"))
    job = await Taskset("pair", rows, taskset_id="ts-1").run(
        agent, runtime=LocalRuntime(checked()), group=2
    )

    (registered,) = reporting.requests("api", "POST", JOB_ENTER)
    entered = {r.path.split("/")[3]: r.json for r in reporting.requests("api", "POST", TRACE_ENTER)}
    assert registered.path == f"/v2/trace/job/{job.id}/enter"
    assert (registered.json["group"], registered.json["taskset_id"]) == (2, "ts-1")
    assert f"job: {reporting.url('web')}/jobs/{uuid.UUID(job.id)}" in caplog.messages
    assert set(entered) == {trace.trace_id for trace in job.traces}
    assert {(e["job_id"], e["model"]) for e in entered.values()} == {(job.id, "claude-test")}
    assert sorted((e["task_slug"], e["group_id"]) for e in entered.values()) == sorted(
        (trace.slug, trace.group_id) for trace in job.traces
    )


async def test_a_rollout_given_a_job_reports_none_of_its_own(reporting: FakeServices) -> None:
    job_id = "a" * 32

    await rollout(
        Task(env="checked", id="check"),
        ScriptedAgent("yes"),
        runtime=LocalRuntime(checked()),
        job_id=job_id,
    )

    (entered,) = reporting.bodies("api", "POST", TRACE_ENTER)
    assert (reporting.requests("api", "POST", JOB_ENTER), entered["job_id"]) == ([], job_id)


async def test_runs_given_one_job_report_under_it_in_one_process_or_many(
    reporting: FakeServices,
) -> None:
    known = uuid.uuid4().hex
    first = Job(name="forge", id=known, group=2)
    second = Job(name="forge", id=known, group=2)

    for job in (first, first, second):
        await Task(env="checked", id="check").run(
            ScriptedAgent("yes"), runtime=LocalRuntime(checked()), job=job
        )

    registered = {r.path.split("/")[4] for r in reporting.requests("api", "POST", JOB_ENTER)}
    assert {uuid.UUID(job_id).hex for job_id in registered} == {known}
    assert {(b["name"], b["group"]) for b in reporting.bodies("api", "POST", JOB_ENTER)} == {
        ("forge", 2)
    }
    assert {e["job_id"] for e in reporting.bodies("api", "POST", TRACE_ENTER)} == {known}
    assert (len(first.traces), len(second.traces)) == (4, 2)


async def test_a_graded_rollout_reports_its_reward_evaluation_and_metadata(
    reporting: FakeServices,
) -> None:
    env = Environment("graded")
    stdout = "PASS\n" * 20_000

    @env.template()
    async def check():
        yield "go"
        yield {
            "score": 0.5,
            "schema_version": "qa.v1",
            "info": {"stdout": stdout},
            "subscores": [{"name": "format", "weight": 1.0, "value": 0.5, "info": {"seen": True}}],
        }

    class Annotating(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "x"
            run.trace.extra["turns"] = 3

    await check().run(Annotating())

    (exited,) = reporting.bodies("api", "POST", TRACE_EXIT)
    assert (exited["status"], exited["reward"], exited["metadata"]["turns"]) == (
        "completed",
        0.5,
        3,
    )
    evaluation = exited["evaluation_result"]
    assert (evaluation["score"], evaluation["schema_version"]) == (0.5, "qa.v1")
    assert "info" not in evaluation
    (subscore,) = evaluation["subscores"]
    assert (subscore["name"], subscore["value"], "info" in subscore) == ("format", 0.5, False)

    assert flush(timeout=10)
    (graded,) = [
        span["attributes"]["hud.payload"]["task_call"]["result"]
        for request in reporting.requests("telemetry", "POST", "/trace/{id}/telemetry-upload")
        for span in request.json["telemetry"]
        if span["attributes"].get("hud.schema") == "hud.step.v2"
        and span["attributes"]["hud.payload"].get("task_call", {}).get("phase") == "evaluate"
    ]
    assert graded["info"] == {"stdout": stdout}
    assert graded["subscores"][0]["info"] == {"seen": True}


async def test_a_trace_exit_retry_keeps_the_original_metadata(reporting: FakeServices) -> None:
    usage: JsonObject = {"tokens": 3}
    loop = asyncio.get_running_loop()

    class Metered(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.extra["usage"] = usage
            run.trace.content = "yes"

    def reject_first(request: Request) -> Reply:
        if len(reporting.requests("api", "POST", request.path)) == 1:
            loop.call_soon_threadsafe(usage.update, {"tokens": 99})
            return Reply(status=503, json={})
        return Reply(json={})

    reporting.route("api", "POST", TRACE_EXIT, handler=reject_first)
    await Task(env="checked", id="check").run(Metered(), runtime=LocalRuntime(checked()))

    first, retry = reporting.bodies("api", "POST", TRACE_EXIT)
    assert first["metadata"] == {"usage": {"tokens": 3}}
    assert usage == {"tokens": 99}
    assert retry == first


async def test_a_rollout_whose_agent_raised_reports_its_error_beside_its_grade(
    reporting: FakeServices,
) -> None:
    class RaisesAfter(Agent):
        async def __call__(self, run: Run) -> None:
            run.trace.content = "yes"
            raise RuntimeError("agent exploded")

    await Task(env="checked", id="check").run(RaisesAfter(), runtime=LocalRuntime(checked()))

    (exited,) = reporting.bodies("api", "POST", TRACE_EXIT)
    assert (exited["status"], exited["reward"], exited["error"]) == (
        "error",
        1.0,
        "[agent loop] RuntimeError: agent exploded",
    )


async def test_a_rollout_that_never_launched_reports_where_it_failed(
    reporting: FakeServices,
) -> None:
    @asynccontextmanager
    async def unavailable(task: Task) -> AsyncGenerator[Runtime]:
        raise RuntimeError("no host")
        yield Runtime("tcp://127.0.0.1:1")

    await rollout(Task(env="checked", id="check"), ScriptedAgent("yes"), runtime=unavailable)

    (exited,) = reporting.bodies("api", "POST", TRACE_EXIT)
    assert (exited["status"], exited["reward"]) == ("error", 0.0)
    assert "evaluation_result" not in exited
    assert exited["error"].startswith("[provisioning] ")
    assert "no host" in exited["error"]


async def test_a_cancelled_rollout_still_closes_its_trace(reporting: FakeServices) -> None:
    started = asyncio.Event()

    class Waits(Agent):
        async def __call__(self, run: Run) -> None:
            started.set()
            await asyncio.Event().wait()

    running = asyncio.create_task(
        Task(env="checked", id="check").run(Waits(), runtime=LocalRuntime(checked()))
    )
    await started.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    (exited,) = reporting.bodies("api", "POST", TRACE_EXIT)
    assert exited["status"] == "cancelled"


@pytest.mark.parametrize(
    "variables",
    [{"HUD_API_KEY": None}, {"HUD_TELEMETRY_ENABLED": "0"}],
    ids=["telemetry-on-without-a-key", "a-key-with-telemetry-off"],
)
async def test_nothing_is_reported_unless_telemetry_is_on_with_a_key(
    variables: dict[str, str | None], reporting: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(**variables)

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )

    assert (job.reward, reporting.requests()) == (1.0, [])


TRACE_ID = "b" * 32


AMBIENTS = [("a" * 32, "a" * 32), (str(uuid.UUID(TRACE_ID)), None)]


AMBIENT_IDS = ["another-trace-is-the-parent", "its-own-trace-is-not-its-parent"]


async def start_in_process(ambient: str, start: Callable[[], Awaitable[None]]) -> None:
    with set_trace_context(ambient):
        await start()


async def start_from_an_mcp_tool(ambient: str, start: Callable[[], Awaitable[None]]) -> None:
    server = FastMCP("starter")

    @server.tool
    async def start_rollout() -> str:
        await start()
        return "started"

    async with mcp_server(server) as capability:
        client = await MCPClient.connect(capability)
        try:
            with set_trace_context(ambient):
                await client.call_tool("start_rollout", {})
        finally:
            await client.close()


@pytest.mark.parametrize("started", [start_in_process, start_from_an_mcp_tool])
@pytest.mark.parametrize(("ambient", "parent"), AMBIENTS, ids=AMBIENT_IDS)
async def test_the_trace_record_names_the_parent_trace(
    started: Callable[[str, Callable[[], Awaitable[None]]], Awaitable[None]],
    ambient: str,
    parent: str | None,
    reporting: FakeServices,
) -> None:
    async def start() -> None:
        await rollout(
            Task(env="checked", id="check"),
            ScriptedAgent("yes"),
            runtime=LocalRuntime(checked()),
            trace_id=TRACE_ID,
        )

    await started(ambient, start)

    (entered,) = reporting.bodies("api", "POST", "/v2/trace/{id}/enter")
    assert entered.get("parent_trace_id") == parent
