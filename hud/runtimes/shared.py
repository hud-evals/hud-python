from __future__ import annotations

import asyncio
import contextlib
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from hud.types.runtime import RuntimeLimits

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Hashable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Provider, Runtime, RuntimeConfig


@dataclass(slots=True)
class _Host:
    machine: Runtime
    closing: contextlib.AsyncExitStack
    retires_at: float
    leases: int = 0

    @property
    def retired(self) -> bool:
        return asyncio.get_running_loop().time() >= self.retires_at

    async def close_if_done(self) -> None:
        if self.retired and not self.leases:
            await self.closing.aclose()


class Shared:
    """Up to ``width`` rollouts share each host, one per name and config; verifiers don't count."""

    def __init__(self, inner: Provider, *, width: int) -> None:
        if width < 1:
            raise ValueError("Shared width must be >= 1")
        self.inner = inner
        self.width = width
        self._boot = asyncio.Lock()
        self._semaphores: dict[Hashable, asyncio.Semaphore] = {}
        self._hosts: dict[Hashable, _Host] = {}
        self._booted = contextlib.AsyncExitStack()
        self._leasing: set[asyncio.Task[object] | None] = set()
        self._opens = 0

    async def __aenter__(self) -> Self:
        self._opens += 1
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._opens -= 1
        if self._opens == 0:
            self._hosts.clear()
            self._semaphores.clear()
            await self._booted.pop_all().aclose()

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        if self._opens == 0:
            raise RuntimeError(
                "Shared hosts outlive single rollouts; lease inside the scope "
                "(Taskset.run opens it for you, or wrap calls in `async with Shared(...)`)"
            )
        asked = config.model_dump_json(exclude_unset=True) if config else ""
        key = (name, asked, tuple(ports), nested)
        return self._lease(key, self.inner(name, config, ports=ports, nested=nested))

    @asynccontextmanager
    async def _lease(
        self, key: Hashable, starting: AbstractAsyncContextManager[Runtime]
    ) -> AsyncGenerator[Runtime]:
        rollout = asyncio.current_task()
        if rollout in self._leasing:
            async with self._host(key, starting) as machine:
                yield machine
            return
        async with (
            self._semaphores.setdefault(key, asyncio.Semaphore(self.width)),
            self._host(key, starting) as machine,
        ):
            self._leasing.add(rollout)
            try:
                yield machine
            finally:
                self._leasing.remove(rollout)

    @asynccontextmanager
    async def _host(
        self, key: Hashable, starting: AbstractAsyncContextManager[Runtime]
    ) -> AsyncGenerator[Runtime]:
        now = asyncio.get_running_loop().time
        async with self._boot:
            host = self._hosts.get(key)
            if host is not None:
                await host.close_if_done()
            if host is None or host.retired:
                closing = await self._booted.enter_async_context(contextlib.AsyncExitStack())
                machine = await closing.enter_async_context(starting)
                limit = (machine.config.limits or RuntimeLimits()).run_timeout_s
                host = _Host(machine, closing, now() + (limit or math.inf))
                self._hosts[key] = host
            host.leases += 1
        try:
            yield host.machine
        except (asyncio.CancelledError, OSError, EOFError, RuntimeError):
            host.retires_at = now()
            raise
        finally:
            host.leases -= 1
            await host.close_if_done()
