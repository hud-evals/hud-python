from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from hud import Environment, HudTask
from hud.agents import PiAgent
from hud.eval.run import rollout
from hud.runtimes import LocalRuntime
from hud.telemetry.span import PAYLOAD_ATTRIBUTE, SCHEMA_ATTRIBUTE, TRACE_ROOT_SCHEMA
from hud.types import Step
from tests.fixtures import clis

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud, HudEnv
    from tests.fixtures.services import FakeServices

TRACE_ID = "03dd2a73-d3df-4d10-a54a-e3d87c2d530d"
COMPACT_TRACE_ID = "03dd2a73d3df4d10a54ae3d87c2d530d"
EVENTS: list[dict[str, Any]] = [
    {
        "kind": "agent_message",
        "text": "Splitting at [len(s) // 2] and [bold]this[/bold]",
        "reasoning": "Think about the middle.",
        "tool_calls": [{"name": "bash", "arguments": {"command": "ls"}}],
    },
    {"kind": "tool_call", "tool_name": "bash", "result_text": "a.txt\nb.txt"},
    {"kind": "tool_call", "tool_name": "bash", "error": "exit status 1"},
    {
        "kind": "agent_message",
        "text": "done",
        "tool_calls": [{"name": "write", "arguments": '{"path": "REPO'}],
        "error": "max steps reached",
    },
]


@pytest.fixture
def events(signed_in: FakeServices) -> None:
    trace = {"events": EVENTS, "status": "completed", "reward": 0.5}
    signed_in.route("api", "GET", f"/v2/trace/{COMPACT_TRACE_ID}/events", json=trace)
    signed_in.route("api", "GET", f"/v2/trace/{TRACE_ID}/events", json=trace)


def test_a_platform_trace_prints_the_models_text_verbatim(hud: Hud, events: None) -> None:
    result = hud("trace", "get", COMPACT_TRACE_ID)

    assert result.exit_code == 0, result
    for shown in (EVENTS[0]["text"], EVENTS[0]["reasoning"], "exit status 1", "max steps reached"):
        assert shown in result.stdout


WRITE_CALL = {
    "type": "toolCall",
    "id": "call-1",
    "name": "write",
    "arguments": {"path": "REPORT.md", "content": "PASS"},
}


async def write_a_report(hud_env: HudEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    hud_env.set(HUD_TRACE_DIR="spans")
    workspace = tmp_path / "workspace"
    stub = clis.Stub(
        workspace / ".stub",
        "pi",
        stdout=clis.jsonl(
            clis.PI_STARTED,
            {"type": "message_start"},
            clis.pi_assistant(WRITE_CALL, stop="toolUse"),
            clis.pi_tool_result("call-1", "write", "Successfully wrote 4 bytes to REPORT.md"),
            {"type": "message_start"},
            clis.pi_assistant({"type": "text", "text": "Wrote it."}),
            clis.PI_SETTLED,
        ),
    )
    stub.install()
    env = Environment("report")
    env.workspace(workspace, guest_path=str(workspace), env=stub.shell_env())

    @env.template()
    async def write_report():
        yield "Write PASS to REPORT.md."
        yield 1.0

    trace = await rollout(
        HudTask(env="report", id="write_report"), PiAgent(), runtime=LocalRuntime(env)
    )
    assert trace.reward == 1.0
    assert trace.trace_id is not None
    return trace.trace_id


async def test_a_local_trace_lists_tool_calls_with_their_results(
    hud: Hud,
    signed_in: FakeServices,
    hud_env: HudEnv,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_id = await write_a_report(hud_env, tmp_path, monkeypatch)

    result = hud("trace", "get", trace_id, "--json", cwd=tmp_path)

    assert result.exit_code == 0, result
    setup, prompt, call_write, written, answer, graded, outcome = result.json
    assert [event["kind"] for event in result.json] == [
        "scenario_setup",
        "user_message",
        "agent_message",
        "tool_call",
        "agent_message",
        "scenario_evaluate",
        "outcome",
    ]
    assert prompt["text"] == "Write PASS to REPORT.md."
    assert call_write["tool_calls"][0]["name"] == written["tool_name"] == "write"
    assert written["arguments"] == WRITE_CALL["arguments"]
    assert "4 bytes" in written["result_text"]
    assert answer["text"] == "Wrote it."
    assert (setup["name"], graded["name"]) == ("write_report", "write_report")
    assert (outcome["status"], outcome["reward"]) == ("completed", 1.0)


def written_by_0_6(spans: Path) -> None:
    records = [json.loads(line) for line in spans.read_text().splitlines()]
    for record in records:
        attributes = record["attributes"]
        payload = attributes.get(PAYLOAD_ATTRIBUTE)
        if attributes.get(SCHEMA_ATTRIBUTE) == TRACE_ROOT_SCHEMA:
            attributes[SCHEMA_ATTRIBUTE] = "hud.trace.v1"
            payload.update(status="error", stop_reason="timeout")
        if attributes.get(SCHEMA_ATTRIBUTE) == Step.schema_tag:
            attributes[SCHEMA_ATTRIBUTE] = "hud.step.v1"
            payload.setdefault("messages", [])
            if payload.get("source") == "agent":
                payload.update(done=False, stop_reason=None)
                payload["finish_reason"] = {"tool_calls": "toolUse"}.get(
                    payload["finish_reason"], payload["finish_reason"]
                )
            image = {"type": "image", "data": "aW1n", "mimeType": "image/png"}
            if payload.get("source") == "user":
                payload["messages"].append({"role": "user", "content": image})
            if payload.get("source") == "tool":
                content = [*payload["result"]["content"], image]
                payload["result"] = {"content": content, "isError": True}
    spans.write_text("".join(json.dumps(record) + "\n" for record in records))


async def test_a_local_trace_written_by_0_6_renders(
    hud: Hud,
    signed_in: FakeServices,
    hud_env: HudEnv,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_id = await write_a_report(hud_env, tmp_path, monkeypatch)
    written_by_0_6(tmp_path / "spans" / f"{uuid.UUID(trace_id).hex}.jsonl")

    result = hud("trace", "get", trace_id, "--json", cwd=tmp_path)

    assert result.exit_code == 0, result
    agent = [event for event in result.json if event["kind"] == "agent_message"]
    assert [(event["text"], event["finish_reason"]) for event in agent][-2:] == [
        (None, "toolUse"),
        ("Wrote it.", "stop"),
    ]
    (prompt,) = [event for event in result.json if event["kind"] == "user_message"]
    assert prompt["text"] == "Write PASS to REPORT.md."
    (written,) = [event for event in result.json if event["kind"] == "tool_call"]
    assert "4 bytes" in written["error"]
    assert result.json[-1]["status"] == "timeout"


async def test_a_local_trace_renders_despite_a_record_cut_short(
    hud: Hud,
    signed_in: FakeServices,
    hud_env: HudEnv,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_id = await write_a_report(hud_env, tmp_path, monkeypatch)
    spans = tmp_path / "spans" / f"{uuid.UUID(trace_id).hex}.jsonl"
    complete = spans.read_text()
    spans.write_text(complete + complete.splitlines()[-1][:40])

    result = hud("trace", "get", trace_id, cwd=tmp_path)

    assert result.exit_code == 0, result
    assert "Wrote it." in result.stdout
