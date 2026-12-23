from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from starlette.responses import Response

from hud import HudTask, Taskset, rollout
from hud.runtimes import HUDRuntime
from tests.conftest import eventually
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.runtimes.conftest import SESSION, SESSIONS, TUNNEL, host_on_runtime, tunnel
from tests.serving import serving

if TYPE_CHECKING:
    from starlette.websockets import WebSocket

    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices


async def test_a_reported_run_opens_its_hosted_environment_under_its_trace(
    reporting: FakeServices,
) -> None:
    row = HudTask(env="checked", id="check")

    async with serving(checked()) as served:
        host_on_runtime(reporting, served.url)
        job = await Taskset("remote", [row], taskset_id="ts-1").run(
            ScriptedAgent("yes"), runtime=HUDRuntime("checked")
        )

    (trace,) = job.traces
    assert trace.reward == 1.0
    trace_id = str(uuid.UUID(trace.trace_id))
    (entered,) = reporting.requests("api", "POST", "/v2/trace/{id}/enter")
    assert entered.path == f"/v2/trace/{trace.trace_id}/enter"
    (created,) = reporting.requests("runtime", "POST", SESSIONS)
    assert (created.bearer, created.json) == ("k", {"environment": "checked", "trace_id": trace_id})
    assert {
        (tunnel.params["id"], tunnel.bearer) for tunnel in reporting.requests("runtime", "WS")
    } == {("sess-1", "k")}
    assert len(reporting.requests("runtime", "DELETE", SESSION)) == 1


async def test_with_telemetry_off_the_hosted_environment_opens_without_a_trace(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k", HUD_TELEMETRY_ENABLED="0")
    row = HudTask(env="checked", id="check")

    async with serving(checked()) as served:
        host_on_runtime(services, served.url)
        job = await Taskset("remote", [row], taskset_id="ts-1").run(
            ScriptedAgent("yes"), runtime=HUDRuntime("checked")
        )

    (trace,) = job.traces
    assert trace.reward == 1.0
    (created,) = services.requests("runtime", "POST", SESSIONS)
    assert created.json == {"environment": "checked"}
    assert services.requests("api", "POST", "/v2/trace/{id}/enter") == []
    assert len(services.requests("runtime", "DELETE", SESSION)) == 1


async def test_a_refused_session_fails_the_run_with_the_platform_reason(
    reporting: FakeServices,
) -> None:
    reason = "Trace 1234 is not one of the caller's traces"
    reporting.route(
        "runtime",
        "POST",
        SESSIONS,
        status=400,
        json={"error": "bad_request", "source": "user", "detail": reason},
    )

    trace = await rollout(
        HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=HUDRuntime("checked")
    )

    assert trace.grade.is_error
    assert trace.error is not None
    assert reason in trace.error
    assert "'checked'" in trace.error


async def dropped(websocket: WebSocket, params: dict[str, str]) -> None:
    await websocket.accept()
    await websocket.close()


async def test_a_tunnel_that_keeps_dropping_ends_at_the_deadline_and_releases_the_session(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("runtime", "POST", SESSIONS, json={"id": "sess-1"})
    services.route("runtime", "DELETE", SESSION, json={})
    services.websocket("runtime", TUNNEL, dropped)

    trace = await rollout(
        HudTask(env="checked", id="check"),
        ScriptedAgent("yes"),
        runtime=HUDRuntime("checked"),
        rollout_timeout=2,
    )

    assert trace.status == "timeout"
    assert trace.error is not None
    assert "during starting task" in trace.error
    await eventually(lambda: len(services.requests("runtime", "DELETE", SESSION)) == 1)


async def test_a_tunnel_that_answers_503_while_warming_up_is_dialed_again_until_it_serves(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("runtime", "POST", SESSIONS, json={"id": "sess-1"})
    services.route("runtime", "DELETE", SESSION, json={})

    async with serving(checked()) as served:
        forward = tunnel(int(served.url.rsplit(":", 1)[1]))

        async def warming(websocket: WebSocket, params: dict[str, str]) -> None:
            if len(services.requests("runtime", "WS")) == 1:
                await websocket.send_denial_response(Response(status_code=503))
                return
            await forward(websocket, params)

        services.websocket("runtime", TUNNEL, warming)
        trace = await rollout(
            HudTask(env="checked", id="check"), ScriptedAgent("yes"), runtime=HUDRuntime("checked")
        )

    assert (trace.reward, trace.grade.is_error) == (1.0, False)
