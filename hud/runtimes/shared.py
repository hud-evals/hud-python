from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Provider, Runtime, RuntimeConfig


class Shared:
    """Up to ``width`` rollouts share each host, one per name and config; verifiers don't count."""

    def __init__(self, inner: Provider, *, width: int) -> None:
        if width < 1:
            raise ValueError("Shared width must be >= 1")
        self.inner = inner
        self.width = width
        self._boot = asyncio.Lock()
        self._semaphores: dict[tuple[str, str], asyncio.Semaphore] = {}
        self._addresses: dict[tuple[str, str], Runtime] = {}
        self._contexts: dict[tuple[str, str], contextlib.AsyncExitStack] = {}
        self._deadlines: dict[tuple[str, str], float] = {}
        self._leasing: set[asyncio.Task[object] | None] = set()
        self._opens = 0

    async def __aenter__(self) -> Self:
        self._opens += 1
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._opens -= 1
        if self._opens == 0:
            contexts, self._contexts = self._contexts, {}
            self._addresses.clear()
            self._deadlines.clear()
            self._semaphores.clear()
            stack = contextlib.AsyncExitStack()
            for context in contexts.values():
                stack.push_async_callback(context.aclose)
            await stack.aclose()

    def __call__(
        self, name: str, config: RuntimeConfig | None, /
    ) -> AbstractAsyncContextManager[Runtime]:
        if self._opens == 0:
            raise RuntimeError(
                "Shared hosts outlive single rollouts; lease inside the scope "
                "(Taskset.run opens it for you, or wrap calls in `async with Shared(...)`)"
            )
        key = (name, config.model_dump_json(exclude_unset=True) if config else "")
        return self._lease(key, self.inner(name, config))

    @asynccontextmanager
    async def _lease(
        self, key: tuple[str, str], starting: AbstractAsyncContextManager[Runtime]
    ) -> AsyncGenerator[Runtime]:
        rollout = asyncio.current_task()
        if rollout in self._leasing:
            yield await self._host(key, starting)
            return
        async with self._semaphores.setdefault(key, asyncio.Semaphore(self.width)):
            host = await self._host(key, starting)
            self._leasing.add(rollout)
            try:
                yield host
            finally:
                self._leasing.remove(rollout)

    async def _host(
        self, key: tuple[str, str], starting: AbstractAsyncContextManager[Runtime]
    ) -> Runtime:
        async with self._boot:
            deadline = self._deadlines.get(key)
            if deadline is not None and deadline <= asyncio.get_running_loop().time():
                self._addresses.pop(key)
                self._deadlines.pop(key)
                await self._contexts.pop(key).aclose()
            if key not in self._addresses:
                context = contextlib.AsyncExitStack()
                address = await context.enter_async_context(starting)
                self._contexts[key] = context
                self._addresses[key] = address
                limits = address.config.limits if address.config is not None else None
                if limits is not None and limits.run_timeout_s is not None:
                    self._deadlines[key] = asyncio.get_running_loop().time() + limits.run_timeout_s
            return self._addresses[key]
