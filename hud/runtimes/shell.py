from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Process, Runtime, Shell, Terminal


@contextlib.asynccontextmanager
async def open_shell(
    runtime: Runtime, *, user: str | int | None, cwd: str | None
) -> AsyncGenerator[Shell]:
    """An agent's way into ``runtime``; leaving the block ends all it opened and refuses more."""
    shell = _Shell(runtime, user, cwd)
    try:
        yield shell
    finally:
        await shell.close()


@final
class _Shell:
    def __init__(self, runtime: Runtime, user: str | int | None, cwd: str | None) -> None:
        self._runtime = runtime
        self._user = user
        self._cwd = cwd
        self._open = True
        self._uses: dict[asyncio.Task[None], asyncio.Event] = {}

    async def close(self) -> None:
        self._open = False
        for leave in self._uses.values():
            leave.set()
        ended = await asyncio.gather(*self._uses, return_exceptions=True)
        if failed := [exc for exc in ended if isinstance(exc, Exception)]:
            why = "; ".join(map(str, failed))
            raise RuntimeError(f"the agent's access could not be cut: {why}") from failed[0]

    @contextlib.asynccontextmanager
    async def _using[T](self, opening: AbstractAsyncContextManager[T]) -> AsyncGenerator[T]:
        if not self._open:
            raise PermissionError("the agent's turn is over")
        opened: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        leave = asyncio.Event()

        async def hold() -> None:
            async with opening as value:
                opened.set_result(value)
                await leave.wait()

        use = asyncio.create_task(hold())
        self._uses[use] = leave
        use.add_done_callback(self._uses.pop)
        try:
            await asyncio.wait((use, opened), return_when=asyncio.FIRST_COMPLETED)
            if opened.done():
                yield opened.result()
        finally:
            leave.set()
            await asyncio.wait((use,))
            use.result()

    def start(
        self,
        argv: Sequence[str],
        /,
        *,
        env: Mapping[str, str] | None = None,
        terminal: Terminal | None = None,
    ) -> AbstractAsyncContextManager[Process]:
        return self._using(
            self._runtime.start(argv, user=self._user, cwd=self._cwd, env=env, terminal=terminal)
        )

    def relay(self, url: str, headers: Mapping[str, str], /) -> AbstractAsyncContextManager[str]:
        return self._using(self._runtime.relay(url, headers))
