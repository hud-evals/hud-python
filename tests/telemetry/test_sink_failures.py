from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from hud import HudTask, rollout
from hud.runtimes import LocalRuntime
from hud.telemetry import flush
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices


async def test_a_span_directory_that_cannot_be_created_does_not_fail_the_run(
    reporting: FakeServices, hud_env: HudEnv, tmp_path: Path
) -> None:
    (tmp_path / "a-file").write_text("")
    hud_env.set(HUD_TRACE_DIR=str(tmp_path / "a-file" / "spans"))

    trace = await rollout(
        HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )

    assert (trace.reward, trace.status) == (1.0, "completed")


async def test_a_telemetry_service_that_is_down_does_not_fail_the_run(
    reporting: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_TELEMETRY_URL="http://127.0.0.1:9")

    trace = await rollout(
        HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )
    assert flush(timeout=10)

    assert (trace.reward, trace.status) == (1.0, "completed")


@pytest.mark.parametrize(
    ("service", "path", "statuses", "gave_up"),
    [
        ("telemetry", "/trace/{id}/telemetry-upload", [503, 503, 200], False),
        ("api", "/v2/trace/job/{id}/enter", [500, 200], False),
        ("api", "/v2/trace/job/{id}/enter", [400], True),
    ],
    ids=[
        "span-uploads-answered-503-until-they-land",
        "a-job-report-answered-500-once",
        "a-job-report-rejected",
    ],
)
async def test_an_unavailable_platform_is_asked_again_and_a_rejection_never_fails_the_run(
    service: str,
    path: str,
    statuses: list[int],
    *,
    gave_up: bool,
    reporting: FakeServices,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reporting.route(service, "POST", path, *(Reply(status=code, json={}) for code in statuses))

    trace = await rollout(
        HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )
    assert flush(timeout=10)

    first, *retries = reporting.requests(service, "POST", path)
    warned = any(r.name == "hud.eval.job" and r.levelno == logging.WARNING for r in caplog.records)
    assert (trace.reward, trace.status) == (1.0, "completed")
    assert bool(retries) is not gave_up
    assert all(retry.json == first.json for retry in retries[: len(statuses) - 1])
    assert warned is gave_up
