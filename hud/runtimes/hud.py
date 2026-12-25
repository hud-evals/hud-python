from __future__ import annotations

import contextlib
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import httpx2

from hud.telemetry import is_reporting
from hud.telemetry.context import get_current_trace_id
from hud.types.runtime import Runtime
from hud.utils.platform import PlatformClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.types.task import Task

logger = logging.getLogger("hud.runtimes")


class HUDRuntime:
    """Lease a session on the deployed environment ``env`` and tunnel to it."""

    def __init__(self, env: str, /) -> None:
        self.env = env
        self._warned_unsupported_config = False

    @asynccontextmanager
    async def __call__(self, task: Task) -> AsyncGenerator[Runtime]:
        if task.runtime_config is not None:
            resources = task.runtime_config.resources
            if (
                resources is not None
                and (
                    resources.gpu is not None
                    or resources.os is not None
                    or resources.tpu is not None
                )
            ) or (
                (
                    task.runtime_config.limits is not None
                    and task.runtime_config.limits.model_dump(exclude_none=True)
                )
                or task.runtime_config.volumes is not None
            ):
                raise ValueError(
                    "HUDRuntime cannot honor this task's declared placement requirements, "
                    "limits or volumes on an "
                    "already-deployed env; run it on a placement that provisions them"
                )
            softly_ignored = sorted(
                name
                for name, value in task.runtime_config
                if value is not None and name not in {"image", "compose"}
            )
            if softly_ignored and not self._warned_unsupported_config:
                self._warned_unsupported_config = True
                logger.warning(
                    "HUDRuntime cannot honor task runtime_config %s on an "
                    "already-deployed env; rollouts proceed on the platform's "
                    "defaults",
                    softly_ignored,
                )
        platform = PlatformClient.from_settings()
        headers = {"Authorization": f"Bearer {platform.require_key()}"}
        runtime_url = platform.runtime_url
        payload = {"environment": self.env}
        trace_id = get_current_trace_id()
        if trace_id is not None and is_reporting():
            with contextlib.suppress(ValueError):
                payload["trace_id"] = str(uuid.UUID(trace_id))
        async with httpx2.AsyncClient(headers=headers, timeout=30.0) as client:
            resp = await client.post(f"{runtime_url}/runtime/sessions", json=payload)
        if resp.is_error:
            try:
                error = resp.json()
            except ValueError:
                error = None
            detail = error.get("detail") if isinstance(error, dict) else None
            raise httpx2.HTTPStatusError(
                f"HUD runtime refused a session for environment {self.env!r} "
                f"({resp.status_code}): {detail if isinstance(detail, str) else resp.text}",
                request=resp.request,
                response=resp,
            )
        session_id = resp.json().get("id")
        if not isinstance(session_id, str):
            raise RuntimeError("Runtime gateway did not return a session id")
        try:
            tunnel_url = re.sub(r"^http", "ws", runtime_url)
            yield Runtime(f"{tunnel_url}/runtime/tunnels/{session_id}", headers=headers)
        finally:
            async with httpx2.AsyncClient(headers=headers, timeout=15.0) as client:
                with contextlib.suppress(Exception):
                    await client.delete(f"{runtime_url}/runtime/sessions/{session_id}")
