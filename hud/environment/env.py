from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import logging
import types
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from hud.types.capability import Capability
from hud.utils.modules import load_module

from .file_tracker import OBSERVATION
from .server import bind
from .task import HudTask
from .workspace import Workspace

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence

    from .file_tracker import ObservationCall, ObservationRecord

LOGGER = logging.getLogger("hud.environment")


class _TaskFunction[**P](Protocol):
    __name__: str
    __doc__: str | None

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> AsyncGenerator[Any, Any]: ...


def _parameter_signature(func: types.FunctionType) -> inspect.Signature:
    params_only = types.FunctionType(
        func.__code__, func.__globals__, func.__name__, func.__defaults__, func.__closure__
    )
    params_only.__kwdefaults__ = func.__kwdefaults__
    params_only.__annotations__ = {
        name: hint for name, hint in func.__annotations__.items() if name != "return"
    }
    return inspect.signature(params_only, eval_str=True)


class TaskTemplate[**P]:
    """A registered ``@env.template``; calling it with args returns a runnable ``HudTask``."""

    def __init__(
        self,
        env: Environment,
        id: str,
        description: str,
        func: _TaskFunction[P],
        *,
        input: Any = None,
        returns: Any = None,
    ) -> None:
        self.env = env
        self.id = id
        self.description = description
        self.func: Callable[..., AsyncGenerator[Any, Any]] = func
        self.input_type = input
        self.return_type = returns
        self.sig = _parameter_signature(cast("types.FunctionType", func))
        functools.update_wrapper(self, func)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> HudTask:
        bound = self.sig.bind(*args, **kwargs)
        return HudTask(
            env=self.env.name, id=self.id, args=dict(bound.arguments), environment=self.env
        )


class Environment:
    """Capabilities and task templates, served over the HUD wire protocol."""

    def __init__(
        self,
        name: str = "environment",
        *,
        version: str = "0.0.1",
        capabilities: Sequence[Capability] | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.capabilities: list[Capability] = []
        self._started = False
        self._hooks_done = False
        for entry in capabilities or []:
            self.add_capability(entry)
        self.tasks: dict[str, TaskTemplate[Any]] = {}
        self._on_start: list[Callable[[], Awaitable[None]]] = []
        self._on_stop: list[Callable[[], Awaitable[None]]] = []
        self._on_task_teardown: list[Callable[[], Awaitable[None]]] = []
        self._workspaces: dict[str, Workspace] = {}

    def template[**P](
        self,
        *,
        id: str | None = None,
        description: str = "",
        input: Any = None,
        returns: Any = None,
    ) -> Callable[[_TaskFunction[P]], TaskTemplate[P]]:
        """Register an async-generator task template; calling it with args returns a ``HudTask``."""

        def decorate(func: _TaskFunction[P]) -> TaskTemplate[P]:
            if not inspect.isasyncgenfunction(func):
                raise TypeError(
                    f"@env.template: {getattr(func, '__qualname__', func)} must be an async "
                    "generator function (`async def ...:` with `yield`)",
                )
            task_id = id or func.__name__
            if task_id in self.tasks:
                raise ValueError(
                    f"template {task_id!r} already registered on env {self.name!r}",
                )
            task = TaskTemplate(
                self,
                task_id,
                description,
                func,
                input=input,
                returns=returns,
            )
            self.tasks[task_id] = cast("TaskTemplate[Any]", task)
            return task

        return decorate

    def initialize(self, fn: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[None]]:
        """Register an initializer, run once before the control channel serves."""
        self._on_start.append(fn)
        return fn

    def shutdown(self, fn: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[None]]:
        """Register a teardown hook (run in reverse order on stop)."""
        self._on_stop.append(fn)
        return fn

    def task_teardown(self, fn: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[None]]:
        """Register a hook run each time a task session ends: cancelled, closed or graded."""
        self._on_task_teardown.append(fn)
        return fn

    async def end_task(self) -> None:
        """Run every task-teardown hook; one that fails is logged and the rest still run."""
        for hook in self._on_task_teardown:
            try:
                await hook()
            except Exception:
                LOGGER.exception("task teardown hook %r failed", hook)

    def add_capability(self, cap: Capability) -> None:
        """Publish concrete wire data, replacing any same-named entry."""
        if not isinstance(cap, Capability):
            raise TypeError(f"add_capability: expected Capability, got {cap!r}")
        if self._hooks_done:
            LOGGER.warning(
                "add_capability(%r) called after @env.initialize hooks have already run — "
                "the capability will not appear in any already-negotiated agent manifest. "
                "Move this call inside an @env.initialize hook.",
                cap.name,
            )
        self.capabilities = [c for c in self.capabilities if c.name != cap.name] + [cap]

    def capability(self, name: str) -> Capability:
        cap = next((c for c in self.capabilities if c.name == name), None)
        if cap is None:
            raise KeyError(f"unknown capability: {name!r}")
        return cap

    def observer(
        self, capability: str, observation: str
    ) -> Callable[[ObservationCall], list[ObservationRecord]]:
        """What answers ``observation`` of ``capability``; ``ValueError`` when nothing serves it."""
        workspace = self._workspaces.get(capability)
        if workspace is None or workspace.file_tracker is None or observation != OBSERVATION:
            raise ValueError(f"capability {capability!r} serves no observation {observation!r}")
        return workspace.file_tracker.observe

    def workspace(
        self,
        root: Path | str,
        *,
        name: str = "shell",
        track_files: bool = True,
        **kwargs: Any,
    ) -> Workspace:
        if name in self._workspaces:
            raise ValueError(f"workspace capability {name!r} is already attached")
        ws = Workspace(root, track_files=track_files, **kwargs)
        self._workspaces[name] = ws

        @self.initialize
        async def _up() -> None:
            await ws.start()
            self.add_capability(ws.capability(name))

        @self.shutdown
        async def _down() -> None:
            await ws.stop()

        return ws

    async def start(self) -> None:
        """Run ``@env.initialize`` hooks; idempotent until ``stop``."""
        if self._started:
            return
        self._started = True
        for hook in self._on_start:
            await hook()
        self._hooks_done = True

    async def stop(self) -> None:
        """Run ``@env.shutdown`` hooks in reverse order (best-effort)."""
        for hook in reversed(self._on_stop):
            with contextlib.suppress(Exception):
                await hook()
        self._started = False
        self._hooks_done = False

    @asynccontextmanager
    async def serve(self, *, host: str, port: int) -> AsyncGenerator[int]:
        """Start this environment and serve its control channel; yields the bound port."""
        try:
            await self.start()
            async with bind(self, host, port) as server:
                yield server.sockets[0].getsockname()[1]
        finally:
            await self.stop()

    async def open_session(self) -> None:
        """Start every workspace's sandbox before a new session's first command."""
        for workspace in self._workspaces.values():
            await workspace.sandbox_pid()


def load_environment(target: str | Path, args: Mapping[str, str] | None = None) -> Environment:
    """The environment that ``file.py``, ``file.py:name`` or ``module:attribute`` names."""
    text = str(target)
    source, _, name = (text, "", "") if text.endswith(".py") else text.rpartition(":")
    if not source:
        raise ValueError(f"{text!r} is not an environment: give file.py or module:attribute")
    if not source.endswith(".py"):
        named = getattr(importlib.import_module(source), name)
        env = named(**args or {}) if args or not isinstance(named, Environment) else named
        if not isinstance(env, Environment):
            raise ValueError(f"{text} is {env!r}, not an Environment")
        return env
    if args:
        raise ValueError(f"only a factory, as module:attribute, takes arguments; got {text}")
    file = Path(source)
    beside = file.with_name("env.py")
    for path in (file, beside) if beside.is_file() else (file,):
        values = vars(load_module(path)).values()
        found = {id(env): env for env in values if isinstance(env, Environment)}
        chosen = [env for env in found.values() if name in ("", env.name)]
        if len(chosen) > 1:
            names = ", ".join(env.name for env in chosen)
            raise ValueError(
                f"{path} has several environments ({names}); select one by name: {path}:NAME"
            )
        if chosen:
            return chosen[0]
    wanted = f"environment named {name!r}" if name else "Environment"
    raise ValueError(f"no {wanted} in {file} or the env.py beside it")


HudTask.model_rebuild()
