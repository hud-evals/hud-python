from __future__ import annotations

import asyncio
import contextlib
import sys
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast
from weakref import WeakValueDictionary

from hud.types.runtime import Runtime, RuntimeConfig
from hud.utils.process import (
    OUTPUT_DRAIN_TIMEOUT,
    create_process_group_exec,
    finish_output,
    output_writer,
    stream_output,
)

from .serve import CONTROL_PORT, PORT_ANNOUNCEMENT

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from hud.types.runtime import Streams
    from hud.utils.process import ProcessGroup

    from .serve import Servable


_TURNS: WeakValueDictionary[tuple[Servable, asyncio.AbstractEventLoop], asyncio.Lock] = (
    WeakValueDictionary()
)


class _ThisMachine(Runtime):
    name = "this machine"
    config = RuntimeConfig()

    def __init__(self, port: int, *, process: ProcessGroup | None = None) -> None:
        self._port = port
        self._process = process

    async def connect(self, port: int, /) -> Streams:
        if port != CONTROL_PORT:
            raise ValueError(f"{self.name} serves an environment on {CONTROL_PORT}, not {port}")
        if self._process is not None and self._process.returncode is not None:
            raise RuntimeError(f"the environment exited with code {self._process.returncode}")
        return await asyncio.open_connection("127.0.0.1", self._port)


class LocalRuntime:
    """Serve an environment in this process on a loopback port; a callable is given its name."""

    def __init__(
        self,
        source: Servable | Callable[[str], Servable],
        /,
        *,
        ready_timeout: float = 300.0,
    ) -> None:
        self.ready_timeout = ready_timeout
        self._build = (
            cast("Callable[[str], Servable]", source) if callable(source) else lambda _name: source
        )

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        if config is not None:
            raise ValueError(f"LocalRuntime does not support the runtime_config of {name!r}")
        return self._serve(name)

    @asynccontextmanager
    async def _serve(self, name: str) -> AsyncGenerator[Runtime]:
        servable = self._build(name)
        turn = _TURNS.setdefault((servable, asyncio.get_running_loop()), asyncio.Lock())
        async with turn, contextlib.AsyncExitStack() as stack:
            async with asyncio.timeout(self.ready_timeout):
                port = await stack.enter_async_context(servable.serve(host="127.0.0.1", port=0))
            yield _ThisMachine(port)


class SubprocessRuntime:
    """Serve the environment a task names, from the file ``source``, in a child process."""

    def __init__(
        self,
        source: str | Path,
        *,
        ready_timeout: float = 300.0,
    ) -> None:
        self.source = Path(source).resolve()
        self.ready_timeout = ready_timeout

    def __call__(
        self,
        name: str,
        config: RuntimeConfig | None,
        /,
        *,
        ports: Sequence[int] = (),
        nested: bool = False,
    ) -> AbstractAsyncContextManager[Runtime]:
        if config is not None:
            raise ValueError(f"SubprocessRuntime does not support the runtime_config of {name!r}")
        if not self.source.is_file():
            raise FileNotFoundError(f"SubprocessRuntime: no file at {self.source}")
        return self._serve(name)

    @asynccontextmanager
    async def _serve(self, name: str) -> AsyncGenerator[Runtime]:
        proc = await create_process_group_exec(
            sys.executable,
            "-m",
            "hud.environment",
            f"{self.source.name}:{name}",
            term_timeout=10.0,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.source.parent,
        )
        output = cast("asyncio.StreamReader", proc.stdout)
        error = cast("asyncio.StreamReader", proc.stderr)
        output_tail: deque[str] = deque(maxlen=50)
        error_tail: deque[str] = deque(maxlen=50)
        stdout_drain: asyncio.Task[None] | None = None

        def capture_error(text: str) -> None:
            error_tail.append(text.strip()[-1024:])

        stderr_drain = asyncio.create_task(stream_output(error, sys.stderr, capture=capture_error))
        try:
            write_stdout, finish_stdout = output_writer(
                sys.stdout,
                capture=lambda text: output_tail.append(text.strip()[-1024:]),
            )

            async def read_port() -> int | None:
                line_continues = False
                while True:
                    eof = False
                    try:
                        line = await output.readuntil()
                    except asyncio.LimitOverrunError as exc:
                        line = await output.read(exc.consumed)
                        line_continues = True
                    except asyncio.IncompleteReadError as exc:
                        line = exc.partial
                        eof = True
                    if not line:
                        return None
                    if not line_continues:
                        text = line.decode("utf-8", "replace").strip()
                        if text.startswith(PORT_ANNOUNCEMENT):
                            return int(text.removeprefix(PORT_ANNOUNCEMENT))
                    write_stdout(line)
                    line_continues = not line.endswith(b"\n")
                    if eof:
                        return None

            reading = asyncio.create_task(read_port())
            exited = asyncio.create_task(proc.wait())
            try:
                async with asyncio.timeout(self.ready_timeout):
                    await asyncio.wait((reading, exited), return_when=asyncio.FIRST_COMPLETED)
                    if not reading.done():
                        await asyncio.wait((reading,), timeout=OUTPUT_DRAIN_TIMEOUT)
            finally:
                exited.cancel()
                reading.cancel()
                await asyncio.gather(reading, exited, return_exceptions=True)
                finish_stdout()
            port = None if reading.cancelled() else reading.result()
            if port is None:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(1.0):
                        await proc.wait()
                await finish_output(stderr_drain)
                tail = "\n".join((*output_tail, *error_tail)).strip()
                detail = f":\n{tail}" if tail else " (no output captured)"
                status = (
                    f"exited with code {proc.returncode}"
                    if proc.returncode is not None
                    else "closed stdout"
                )
                raise RuntimeError(
                    f"spawned env {status} before serving (source: {self.source}){detail}"
                )

            stdout_drain = asyncio.create_task(stream_output(output, sys.stdout))
            yield _ThisMachine(port, process=proc)
        finally:
            await proc.terminate()
            await finish_output(
                *(task for task in (stdout_drain, stderr_drain) if task is not None)
            )
