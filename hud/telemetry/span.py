from __future__ import annotations

import uuid
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

SCHEMA_ATTRIBUTE = "hud.schema"
PAYLOAD_ATTRIBUTE = "hud.payload"
TASK_RUN_ID_ATTRIBUTE = "hud.task_run_id"
TRACE_ROOT_SCHEMA = "hud.trace.v2"


class Span(BaseModel):
    """An OpenTelemetry-shaped span; its HUD trace id is the ``hud.task_run_id`` attribute."""

    name: str
    trace_id: str = Field(pattern=r"^[0-9a-fA-F]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-fA-F]{16}$")

    start_time: AwareDatetime
    end_time: AwareDatetime

    status_code: Literal["OK", "ERROR"]
    status_message: str | None = None

    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


def new_span_id() -> str:
    return uuid.uuid4().hex[:16]


def normalize_trace_id(trace_id: str) -> str:
    try:
        return uuid.UUID(trace_id).hex
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, f"hud.task_run:{trace_id}").hex
