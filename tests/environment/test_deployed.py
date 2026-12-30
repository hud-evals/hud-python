from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest
from starlette.responses import Response

from hud import HudTask, Taskset, rollout
from hud.types import RuntimeConfig, RuntimeGPU, RuntimeLimits, RuntimeResources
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
    row = HudTask(env="checked", id="check").at("hud")

    async with serving(checked()) as served:
        host_on_runtime(reporting, served.name)
        job = await Taskset("remote", [row], taskset_id="ts-1").run(ScriptedAgent("yes"))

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
    row = HudTask(env="checked", id="check").at("hud")

    async with serving(checked()) as served:
        host_on_runtime(services, served.name)
        job = await Taskset("remote", [row], taskset_id="ts-1").run(ScriptedAgent("yes"))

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

    trace = await rollout(HudTask(env="checked", id="check").at("hud"), ScriptedAgent("yes"))

    assert trace.grade is None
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
        HudTask(env="checked", id="check").at("hud"), ScriptedAgent("yes"), rollout_timeout=2
    )

    assert trace.status == "timeout"
    await eventually(lambda: len(services.requests("runtime", "DELETE", SESSION)) == 1)


async def test_a_tunnel_that_answers_503_while_warming_up_is_dialed_again_until_it_serves(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("runtime", "POST", SESSIONS, json={"id": "sess-1"})
    services.route("runtime", "DELETE", SESSION, json={})

    async with serving(checked()) as served:
        forward = tunnel(int(served.name.rsplit(":", 1)[1]))

        async def warming(websocket: WebSocket, params: dict[str, str]) -> None:
            if len(services.requests("runtime", "WS")) == 1:
                await websocket.send_denial_response(Response(status_code=503))
                return
            await forward(websocket, params)

        services.websocket("runtime", TUNNEL, warming)
        trace = await rollout(HudTask(env="checked", id="check").at("hud"), ScriptedAgent("yes"))

    assert trace.reward == 1.0


@pytest.mark.parametrize(
    ("config", "setting"),
    [
        (RuntimeConfig(limits=RuntimeLimits(run_timeout_s=60)), "limits"),
        (RuntimeConfig(resources=RuntimeResources(gpu=RuntimeGPU())), "gpu"),
    ],
)
async def test_what_a_deployed_environment_cannot_change_is_refused_before_it_is_leased(
    reporting: FakeServices, config: RuntimeConfig, setting: str
) -> None:
    row = HudTask(env="checked", id="check", runtime_config=config).at("hud")

    trace = await rollout(row, ScriptedAgent("yes"))

    assert trace.error is not None
    assert setting in trace.error
    assert reporting.requests("runtime", "POST", SESSIONS) == []


@pytest.mark.parametrize(
    "address", ["http://host:1", "tcp://elsewhere", "tcp://user:secret@host:1", "tcp://host:1/path"]
)
def test_an_address_that_cannot_be_dialed_is_refused_without_repeating_it(address: str) -> None:
    with pytest.raises(ValueError, match="an address is tcp://host:port") as refused:
        HudTask(env="checked", id="check").at(address)

    assert address not in str(refused.value)
