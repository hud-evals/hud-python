from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, ClassVar, Self

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.types.capability import Capability

LOGGER = logging.getLogger("hud.capabilities")


class CapabilityClient(ABC):
    """Live connection to a ``Capability``; subclasses expose protocol-native methods."""

    protocol: ClassVar[str]

    @classmethod
    @abstractmethod
    async def connect(cls, cap: Capability) -> Self: ...

    @abstractmethod
    async def close(self) -> None: ...

    @classmethod
    @asynccontextmanager
    async def open(cls, capability: Capability) -> AsyncGenerator[Self]:
        if capability.protocol != cls.protocol:
            raise ValueError(
                f"{cls.__name__} speaks {cls.protocol!r}; "
                f"capability {capability.name!r} is {capability.protocol!r}"
            )
        client = await cls.connect(capability)
        try:
            yield client
        except BaseException:
            try:
                await client.close()
            except Exception:
                LOGGER.exception(
                    "closing %s for capability %r failed", cls.__name__, capability.name
                )
            raise
        await client.close()
