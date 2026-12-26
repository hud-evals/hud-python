from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from hud import HudTask, Taskset
from hud.agents import AgentType, PiAgent
from hud.agents.types import PiConfig
from hud.runtimes import HostedRuntime
from hud.types import Solution
from tests.conftest import eventually
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices

SUBMIT = "/v2/rollouts/submit"
POLL = "/v2/trace/{id}"
CANCEL = "/v2/rollouts/cancel"


@pytest.fixture(autouse=True)
def signed_in(hud_env: HudEnv) -> None:
    hud_env.set(HUD_API_KEY="k")


def pi_agent() -> PiAgent:
    return PiAgent(PiConfig(model="test-model"))


async def test_a_hosted_rollout_submits_the_row_and_its_agent_then_polls_to_its_end(
    services: FakeServices, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services:\n  main:\n    image: sums:latest\n")
    services.route("api", "POST", SUBMIT, json={"status": "queued"})
    services.route(
        "api",
        "GET",
        POLL,
        Reply(json={"status": "pending"}),
        Reply(json={"status": "running"}),
        Reply(json={"status": "completed", "reward": 0.5}),
    )
    row = HudTask.model_validate(
        {
            "env": "sums",
            "id": "add",
            "args": {"a": 1, "b": 2},
            "timeout": 45.0,
            "solution": {"actions": [{"protocol": "mqtt", "topic": "door"}]},
            "runtime_config": {"compose": {"document": tmp_path / "compose.yaml"}},
            "verifier": {"env": "judge", "id": "verify", "runtime_config": {"image": "judge:1"}},
        }
    )

    job = await Taskset("sums", [row]).run(pi_agent(), runtime=HostedRuntime(poll_interval=0))

    (trace,) = job.traces
    (submitted,) = services.requests("api", "POST", SUBMIT)
    body = submitted.json
    assert (body["trace_id"], body["job_id"], body["group_id"]) == (
        str(uuid.UUID(trace.trace_id)),
        str(uuid.UUID(job.id)),
        trace.group_id,
    )
    assert (body["env"], body["task"], body["args"]) == ("sums", "add", {"a": 1, "b": 2})
    assert (body["agent"]["type"], body["agent"]["config"]["timeout_seconds"]) == ("pi", 45.0)
    assert body["runtime_config"]["compose"]["document"]["services"]["main"]["image"] == (
        "sums:latest"
    )
    assert (body["verifier"]["env"], body["verifier"]["runtime_config"]) == (
        "judge",
        {"image": "judge:1"},
    )
    assert (trace.reward, trace.status, trace.runtime) == (
        0.5,
        "completed",
        f"hud://trace/{trace.trace_id}",
    )
    assert services.requests("api", "POST", "/v2/trace/{id}/exit") == []


@pytest.mark.parametrize(
    ("state", "reward", "status", "error"),
    [
        pytest.param(
            {"status": "completed", "reward": 0.5, "evaluation_result": {"score": 0.5}},
            0.5,
            "completed",
            None,
            id="completed-with-its-evaluation",
        ),
        pytest.param(
            {
                "status": "completed",
                "reward": 0.5,
                "evaluation_result": {"score": 0.5, "info": None, "content": {"from": "a dict"}},
            },
            None,
            "error",
            "valid dictionary",
            id="an-evaluation-with-mistyped-fields",
        ),
        pytest.param(
            {"status": "completed", "reward": 1.0, "evaluation_result": {"score": True}},
            None,
            "error",
            "valid number",
            id="an-evaluation-with-a-boolean-score",
        ),
        pytest.param(
            {
                "status": "completed",
                "reward": 0.0,
                "evaluation_result": {"score": 0.0, "isError": True, "content": "tests missing"},
            },
            None,
            "error",
            "could not be graded: tests missing",
            id="an-error-grade-from-an-older-sdk",
        ),
        pytest.param(
            {"status": "error", "reward": None, "error": "env exploded"},
            None,
            "error",
            "env exploded",
            id="errored-without-a-reward",
        ),
        pytest.param(
            {"status": "error", "reward": 0.75, "error": "agent exploded"},
            0.75,
            "error",
            "agent exploded",
            id="errored-but-graded",
        ),
        pytest.param(
            {"status": "cancelled", "reward": None},
            None,
            "cancelled",
            None,
            id="cancelled-before-grading",
        ),
        pytest.param(
            {"status": "completed"},
            None,
            "completed",
            None,
            id="completed-without-a-reward",
        ),
        pytest.param(
            {"status": "completed", "evaluation_result": {"score": "high"}},
            None,
            "error",
            "valid number",
            id="an-evaluation-without-a-numeric-score",
        ),
    ],
)
async def test_the_trace_the_platform_ends_with_is_the_runs_outcome(
    state: dict[str, Any],
    reward: float | None,
    status: str,
    error: str | None,
    services: FakeServices,
) -> None:
    services.route("api", "POST", SUBMIT, json={"status": "queued"})
    services.route("api", "GET", POLL, json=state)

    row = HudTask(env="sums", id="add")
    job = await Taskset(row.slug, [row]).run(pi_agent(), runtime=HostedRuntime(poll_interval=0))

    (trace,) = job.traces
    assert (trace.reward, trace.status, trace in job.errors) == (reward, status, reward is None)
    if error is None:
        assert trace.error is None
    else:
        assert trace.error is not None
        assert error in trace.error


@pytest.mark.parametrize(
    "submit_delay", [0, 5], ids=["while-the-platform-runs-it", "before-the-platform-accepts-it"]
)
async def test_a_hosted_rollout_past_its_deadline_is_cancelled_on_the_platform(
    submit_delay: float, services: FakeServices
) -> None:
    services.route("api", "POST", SUBMIT, Reply(json={"status": "queued"}, delay=submit_delay))
    services.route("api", "GET", POLL, json={"status": "running"})
    services.route("api", "POST", CANCEL, json={"status": "accepted"})

    row = HudTask(env="sums", id="add")
    job = await Taskset(row.slug, [row]).run(
        pi_agent(), runtime=HostedRuntime(poll_interval=0), rollout_timeout=1
    )

    (trace,) = job.traces
    assert trace.status == "timeout"
    await eventually(lambda: len(services.requests("api", "POST", CANCEL)) == 1, within=10)
    assert services.bodies("api", "POST", CANCEL) == [{"trace_id": str(uuid.UUID(trace.trace_id))}]


async def test_a_platform_that_refuses_the_cancel_still_leaves_the_run_timed_out(
    services: FakeServices,
) -> None:
    services.route("api", "POST", SUBMIT, json={"status": "queued"})
    services.route("api", "GET", POLL, json={"status": "running"})
    services.route("api", "POST", CANCEL, Reply(status=500, json={"detail": "unavailable"}))

    row = HudTask(env="sums", id="add")
    job = await Taskset(row.slug, [row]).run(
        pi_agent(), runtime=HostedRuntime(poll_interval=0), rollout_timeout=1
    )

    (trace,) = job.traces
    assert trace.status == "timeout"
    assert len(services.requests("api", "POST", CANCEL)) == 1


async def test_cancelling_a_hosted_rollout_cancels_it_on_the_platform(
    services: FakeServices,
) -> None:
    services.route("api", "POST", SUBMIT, json={"status": "queued"})
    services.route("api", "GET", POLL, json={"status": "running"})
    services.route("api", "POST", CANCEL, json={"status": "accepted"})

    row = HudTask(env="sums", id="add")
    pending = asyncio.create_task(
        Taskset(row.slug, [row]).run(pi_agent(), runtime=HostedRuntime(poll_interval=0))
    )
    await eventually(lambda: services.requests("api", "POST", SUBMIT) != [])
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    await eventually(lambda: len(services.requests("api", "POST", CANCEL)) == 1, within=10)


@pytest.mark.parametrize(
    ("agent_type", "sent", "config"),
    [
        ("claude_cli", "claude_cli", {"reasoning_effort": "max", "permission_mode": "plan"}),
        ("codex_cli", "codex_cli", {"sandbox": "read-only", "reasoning_effort": "high"}),
        ("pi", "pi", {"model": "m", "completion_kwargs": {"temperature": 0.2}}),
        ("claude", "claude_cli", {"model": "claude-sonnet-4-6"}),
        ("openai", "codex_cli", {"model": "gpt-5.6"}),
        ("openai_compatible", "pi", {"model": "m"}),
        ("none", "none", {}),
        ("oracle", "oracle", {}),
    ],
)
async def test_a_hosted_run_submits_its_agent_and_keeps_it_on_the_trace(
    agent_type: str, sent: str, config: dict[str, Any], services: FakeServices
) -> None:
    services.route("api", "POST", SUBMIT, json={"status": "queued"})
    services.route("api", "GET", POLL, json={"status": "completed", "reward": 1.0})
    kind = AgentType(agent_type).cls
    agent = kind(kind.config_cls.model_validate({**config, "gateway": True}))

    row = HudTask(env="sums", id="add", solution=Solution(actions=[], answer="5"))
    job = await Taskset(row.slug, [row]).run(agent, runtime=HostedRuntime(poll_interval=0))

    (body,) = services.bodies("api", "POST", SUBMIT)
    assert body["agent"]["type"] == sent
    assert config.items() <= body["agent"]["config"].items()
    (trace,) = job.traces
    assert trace.agent is not None
    assert AgentType(trace.agent.type).cls.load(trace.agent.config).config == agent.config
