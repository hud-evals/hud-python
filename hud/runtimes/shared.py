from __future__ import annotations

import asyncio
import contextlib
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Provider, Runtime
    from hud.types.task import Task


class Shared:
    """Lease provider: up to ``width`` rollouts share each host, one host per runtime config."""

    def __init__(self, inner: Provider, *, width: int) -> None:
        if width < 1:
            raise ValueError("Shared width must be >= 1")
        self.inner = inner
        self.width = width
        self._boot = asyncio.Lock()
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._addresses: dict[str, Runtime] = {}
        self._hosts = contextlib.AsyncExitStack()
        self._deadlines: dict[str, float] = {}
        self._opens = 0

    async def __aenter__(self) -> Self:
        self._opens += 1
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._opens -= 1
        if self._opens == 0:
            hosts, self._hosts = self._hosts, contextlib.AsyncExitStack()
            self._addresses.clear()
            self._deadlines.clear()
            self._semaphores.clear()
            await hosts.aclose()

    def __call__(self, task: Task, /) -> AbstractAsyncContextManager[Runtime]:
        if not task.ports:
            raise ValueError(
                f"Shared needs a task whose environment serves several runs at once; "
                f"give {type(task).__name__} {task.slug!r} a runtime of its own"
            )
        if any(each.verifier and each.verifier.runtime_config for each in (task, *task.then)):
            raise ValueError("Shared cannot run a task whose verifier has a runtime of its own")
        return self._lease(task, self.inner(task))

    @asynccontextmanager
    async def _lease(
        self, task: Task, opening: AbstractAsyncContextManager[Runtime]
    ) -> AsyncGenerator[Runtime]:
        if self._opens == 0:
            raise RuntimeError(
                "Shared hosts outlive single rollouts; lease inside the scope "
                "(Taskset.run opens it for you, or wrap calls in `async with Shared(...)`)"
            )
        key = (
            json.dumps(
                task.runtime_config.model_dump(mode="python", exclude_unset=True),
                sort_keys=True,
                default=str,
            )
            if task.runtime_config is not None
            else ""
        )
        semaphore = self._semaphores.setdefault(key, asyncio.Semaphore(self.width))
        async with semaphore:
            async with self._boot:
                deadline = self._deadlines.get(key)
                if deadline is not None and deadline <= asyncio.get_running_loop().time():
                    self._addresses.pop(key)
                    self._deadlines.pop(key)
                if key not in self._addresses:
                    address = await self._hosts.enter_async_context(opening)
                    self._addresses[key] = address
                    limits = address.config.limits
                    if limits is not None and limits.run_timeout_s is not None:
                        self._deadlines[key] = (
                            asyncio.get_running_loop().time() + limits.run_timeout_s
                        )
                addr = self._addresses[key]
            yield addr
