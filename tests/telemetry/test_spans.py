from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest

from hud import Agent, Environment, HudTask, Taskset
from hud.agents.types import ToolStep
from hud.eval.run import rollout
from hud.runtimes import LocalRuntime
from hud.telemetry import flush
from hud.types import ImageContent, ToolCall, ToolResult
from tests.conftest import ROOT, spans
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run, Trace
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices

UPLOAD = "/trace/{id}/telemetry-upload"


def spans_env() -> Environment:
    env = Environment("spans")

    @env.template()
    async def answer():
        reply = yield "Reply with ok."
        yield 1.0 if reply == "ok" else 0.0

    return env


TASK = HudTask(env="spans", id="answer")


@pytest.mark.parametrize(
    ("uploads", "local_dir", "written_to", "uploaded"),
    [
        pytest.param("0", None, "home", False, id="uploads-off"),
        pytest.param("1", None, "home", True, id="uploads-on"),
        pytest.param("1", "spans", "spans", True, id="uploads-on-with-dir"),
        pytest.param("1", "", None, True, id="local-files-off"),
    ],
)
async def test_spans_are_written_where_the_configuration_says(
    reporting: FakeServices,
    hud_env: HudEnv,
    tmp_path: Path,
    uploads: str,
    local_dir: str | None,
    written_to: str | None,
    *,
    uploaded: bool,
) -> None:
    hud_env.set(
        HUD_TELEMETRY_ENABLED=uploads,
        HUD_TRACE_DIR=str(tmp_path / local_dir) if local_dir else local_dir,
    )
    directories = {"home": hud_env.home / ".hud" / "traces", "spans": tmp_path / "spans"}

    job = await Taskset("t", [TASK]).run(ScriptedAgent("ok"), runtime=LocalRuntime(spans_env()))

    (trace,) = job.traces
    written = {name: spans(trace.trace_id, path) != [] for name, path in directories.items()}
    assert written == {name: name == written_to for name in directories}
    assert flush(timeout=10)
    assert bool(reporting.requests("telemetry", "POST", UPLOAD)) is uploaded


async def test_a_recorded_tool_result_has_snake_case_field_names(
    hud_env: HudEnv, tmp_path: Path
) -> None:
    class Looker(Agent):
        async def __call__(self, run: Run) -> None:
            image = ImageContent(type="image", data="aW1n", mime_type="image/png")
            run.record(ToolStep(call=ToolCall(name="look"), result=ToolResult(content=[image])))
            run.trace.content = "ok"

    hud_env.set(HUD_TRACE_DIR=str(tmp_path / "spans"))

    trace = await rollout(TASK, Looker(), runtime=LocalRuntime(spans_env()))

    (result,) = [
        span["attributes"]["hud.payload"]["result"]
        for span in spans(trace.trace_id, tmp_path / "spans")
        if span["name"] == "step.tool"
    ]
    assert result["is_error"] is False
    assert result["content"][0]["mime_type"] == "image/png"


def upload_env() -> Environment:
    env = Environment("upload")

    @env.template()
    async def answer(*, broken: bool = False):
        reply = yield "Reply with ok."
        if broken:
            raise RuntimeError("grader broke")
        yield 1.0 if reply == "ok" else 0.0

    return env


@pytest.mark.parametrize(
    ("broken", "reward"), [(False, 1.0), (True, None)], ids=["graded", "grading-error"]
)
async def test_every_rollout_step_is_uploaded_to_its_own_trace(
    reporting: FakeServices, *, broken: bool, reward: float | None
) -> None:
    agent = ScriptedAgent("ok")
    task = HudTask(env="upload", id="answer", args={"broken": broken})

    job = await Taskset("t", [task]).run(agent, runtime=LocalRuntime(upload_env()), group=2)

    assert [trace.reward for trace in job.traces] == [reward, reward]
    assert flush(timeout=10)
    uploaded: dict[str, list[dict[str, Any]]] = {}
    for request in reporting.requests("telemetry", "POST", UPLOAD):
        uploaded.setdefault(request.path.split("/")[2].replace("-", ""), []).extend(
            request.json["telemetry"]
        )
    assert sorted(uploaded) == sorted(str(trace.trace_id).replace("-", "") for trace in job.traces)
    for trace_id, sent in uploaded.items():
        assert {span["attributes"]["hud.task_run_id"].replace("-", "") for span in sent} == {
            trace_id
        }
        for span in sent:
            started, ended = (datetime.fromisoformat(span[k]) for k in ("start_time", "end_time"))
            assert started <= ended, span["name"]
        step_statuses = {
            span["status_code"]
            for span in sent
            if span["attributes"].get("hud.schema") == "hud.step.v2"
        }
        assert ("ERROR" in step_statuses) is broken


async def test_flush_returns_false_at_its_deadline_while_an_upload_hangs(
    reporting: FakeServices,
) -> None:
    reporting.route("telemetry", "POST", UPLOAD, Reply(json={}, delay=2.0))

    trace: Trace = await rollout(
        HudTask(env="upload", id="answer"), ScriptedAgent("ok"), runtime=LocalRuntime(upload_env())
    )

    assert trace.reward == 1.0
    assert flush(timeout=0.2) is False
    assert flush(timeout=30) is True
    assert reporting.requests("telemetry", "POST", UPLOAD) != []


@pytest.mark.parametrize("runs", [1, 60])
def test_spans_still_queued_at_interpreter_exit_are_uploaded(
    runs: int, reporting: FakeServices, hud_env: HudEnv, tmp_path: Path
) -> None:
    hud_env.set(HUD_TELEMETRY_URL=reporting.url("telemetry").replace("127.0.0.1", "localhost"))
    script = tmp_path / "rollout_then_exit.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import asyncio
            from hud import Environment, HudTask, rollout
            from hud.runtimes import LocalRuntime
            from tests.fixtures.agents import ScriptedAgent

            env = Environment("upload")

            @env.template()
            async def answer():
                reply = yield "Reply with ok."
                yield 1.0 if reply == "ok" else 0.0

            task = HudTask(env="upload", id="answer")

            async def main():
                agent, runtime = ScriptedAgent("ok"), LocalRuntime(env)
                return await asyncio.gather(
                    *(rollout(task, agent, runtime=runtime) for _ in range({runs}))
                )

            print(*(trace.trace_id for trace in asyncio.run(main())))
            """
        )
    )

    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        cwd=ROOT,
    )

    ended = {
        span["attributes"]["hud.task_run_id"]
        for body in reporting.bodies("telemetry", "POST", UPLOAD)
        for span in body["telemetry"]
        if span["name"] == "trace"
    }
    assert ended == set(completed.stdout.split())
    assert len(ended) == runs
