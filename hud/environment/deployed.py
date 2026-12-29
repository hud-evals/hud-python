from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from pydantic import BaseModel

from hud.runtimes.dial import dialer
from hud.runtimes.resources import require_support
from hud.telemetry import is_reporting
from hud.telemetry.context import get_current_trace_id
from hud.types.runtime import RuntimeConfig
from hud.utils.exceptions import HudError, HudRequestError
from hud.utils.futures import uninterrupted
from hud.utils.platform import PlatformClient

from .client import Served

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

LOGGER = logging.getLogger("hud.environment.deployed")


def leased(name: str, config: RuntimeConfig | None, /) -> AbstractAsyncContextManager[Served]:
    """Lease a session on the environment ``name`` deployed on HUD, at the size it has there."""
    config = config or RuntimeConfig()
    deployed = f"environment {name!r} deployed on HUD"
    if not (config.limits is config.volumes is config.env is None):
        raise ValueError(f"{deployed} does not support runtime_config.limits, .volumes or .env")
    if config.resources is not None:
        require_support(config.resources, provider=deployed, supported={"cpu", "memory_mb"})
        LOGGER.warning("%s keeps its own size, not runtime_config.resources", deployed)
    return uninterrupted(_lease(name))


class _Session(BaseModel):
    id: str


@asynccontextmanager
async def _lease(env: str) -> AsyncGenerator[Served]:
    payload = {"environment": env}
    trace_id = get_current_trace_id()
    if trace_id is not None and is_reporting():
        with contextlib.suppress(ValueError):
            payload["trace_id"] = str(uuid.UUID(trace_id))
    async with PlatformClient() as platform:
        headers = {"Authorization": f"Bearer {platform.settings.require_key()}"}
        runtime_url = platform.settings.runtime_url
        sessions = f"{runtime_url}/runtime/sessions"
        try:
            async with asyncio.timeout(30):
                session = await platform.post(sessions, _Session, json=payload, retry=False)
        except TimeoutError:
            raise TimeoutError(f"HUD opened no session for environment {env!r} in 30s") from None
        except HudRequestError as exc:
            raise HudRequestError(
                f"HUD runtime refused a session for environment {env!r}: {exc.message}",
                exc.status_code,
            ) from exc
        try:
            tunnel = f"{re.sub(r'^http', 'ws', runtime_url)}/runtime/tunnels/{session.id}"
            yield Served(tunnel, dialer(tunnel, headers))
        finally:
            try:
                async with asyncio.timeout(15):
                    await platform.delete(f"{sessions}/{session.id}")
            except (HudError, TimeoutError) as exc:
                LOGGER.warning("releasing HUD session %s failed: %s", session.id, exc)
