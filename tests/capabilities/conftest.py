from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit, urlunsplit

from pydantic import AnyUrl

from hud.types import Capability
from tests.fixtures.relay import relay

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from tests.fixtures.relay import FlakyRelay


CapabilityT = TypeVar("CapabilityT", bound=Capability)


@asynccontextmanager
async def relayed(
    binding: CapabilityT,
) -> AsyncGenerator[tuple[CapabilityT, FlakyRelay]]:
    parts = urlsplit(str(binding.url))
    async with relay(*binding.address) as flaky:
        user = f"{parts.username}@" if parts.username else ""
        netloc = f"{user}127.0.0.1:{flaky.port}"
        url = urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))
        yield binding.model_copy(update={"url": AnyUrl(url)}), flaky
