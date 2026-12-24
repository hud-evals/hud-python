from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import secrets
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Generic, TypeVar, final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from hud.types.environment import Setup
from hud.types.grade import Grade
from hud.types.runtime import session_dir
from hud.types.trace import Observation

from .wire import HudProtocolError, validation_problems

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Generator,
    )
    from pathlib import PurePosixPath

    from hud.types.capability import Capability

    from .env import Environment, TaskTemplate


LOGGER = logging.getLogger("hud.environment.session")

T = TypeVar("T")

current_session_id: ContextVar[str | None] = ContextVar("hud_current_session_id", default=None)


class Answer(BaseModel, Generic[T]):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: T = Field(description="The parsed structured answer")
    raw: str = Field(default="", description="Original answer string before parsing")


def session_state_dir(session_id: str | None = None) -> PurePosixPath:
    """A session's state directory in its host; by default the one whose task code runs."""
    if session_id is None:
        session_id = current_session_id.get()
        if session_id is None:
            raise RuntimeError("session_state_dir() names the current session only in task code")
    return session_dir(session_id)


def _coerce_args(sig: inspect.Signature, args: dict[str, Any]) -> dict[str, Any]:
    coerced: dict[str, Any] = {}
    for name, value in args.items():
        param = sig.parameters.get(name)
        annotation = param.annotation if param is not None else inspect.Parameter.empty
        if annotation in (inspect.Parameter.empty, Any):
            coerced[name] = value
            continue
        try:
            coerced[name] = TypeAdapter(annotation).validate_python(value)
        except ValidationError as exc:
            raise TypeError(f"argument {name!r}: {validation_problems(exc)}") from exc
    return coerced


@final
class Session:
    def __init__(self, env: Environment) -> None:
        self.env = env
        self.session_id = "sess-" + secrets.token_hex(4)
        self._held: tuple[TaskTemplate[Any], AsyncGenerator[Any, Any], Setup] | None = None
        self._opened: set[tuple[str, str]] = set()
        self._dropped: set[tuple[str, str]] = set()

    async def setup(self, task_id: str, args: dict[str, Any]) -> Setup:
        """Set up ``task_id`` in place of the held task; its ``Setup`` holds each run capability."""
        task = self.env.tasks.get(task_id)
        if task is None:
            raise HudProtocolError(f"unknown task: {task_id!r}")
        await self.cancel()
        self._opened.clear()
        self._dropped.clear()
        try:
            task.sig.bind(**args)
        except TypeError as exc:
            raise TypeError(f"task {task.id!r}: bad args {sorted(args)}: {exc}") from exc
        gen: AsyncGenerator[Any, Any] | None = None
        with self._current():
            try:
                gen = task.func(**_coerce_args(task.sig, args))
                first = await gen.__anext__()
                if not isinstance(first, Setup | str | list):
                    raise TypeError(
                        f"task {task.id!r} first yielded {type(first).__name__}; yield a "
                        "`hud.Setup`, a string, or a list of `PromptMessage`"
                    )
                setup = first if isinstance(first, Setup) else Setup(first)
            except BaseException:
                await self._teardown(gen)
                raise
        run = {capability.name: capability for capability in setup.capabilities}
        held = [run.pop(capability.name, capability) for capability in self.env.capabilities]
        setup = Setup(setup.prompt, capabilities=[*held, *run.values()])
        self._held = (task, gen, setup)
        return setup

    def capability(self, name: str) -> Capability:
        """The capability ``name`` as the held run sees it, else the environment's."""
        if self._held is not None:
            for capability in self._held[2].capabilities:
                if capability.name == name:
                    return capability
        return self.env.capability(name)

    async def grade(self, answer: Any) -> Grade:
        held, self._held = self._held, None
        if held is None:
            raise HudProtocolError("no task in progress")
        task, gen, _ = held
        if task.return_type is not None:
            adapter = TypeAdapter(task.return_type)
            raw = answer if isinstance(answer, str) else str(answer)
            try:
                content = (
                    adapter.validate_json(answer)
                    if isinstance(answer, str)
                    else adapter.validate_python(answer)
                )
            except ValidationError:
                content = answer
            answer = Answer(content=content, raw=raw)
        with self._current():
            try:
                evaluation = await gen.asend(answer)
            except StopAsyncIteration:
                evaluation = Grade(
                    content=f"task {task.id!r} ended without yielding a reward", is_error=True
                )
            finally:
                await self._teardown(gen)
        if isinstance(evaluation, (int, float)):
            evaluation = {"score": float(evaluation)}
        try:
            return Grade.model_validate(evaluation, by_name=False)
        except ValidationError as exc:
            raise ValueError(f"task {task.id!r} graded with {validation_problems(exc)}") from exc

    async def observe(self, *, final: bool) -> list[Observation]:
        capabilities = self._held[2].capabilities if self._held else self.env.capabilities
        observed: list[Observation] = []
        for capability in capabilities:
            for name, schema in capability.observations.items():
                key = (capability.name, name)
                if key in self._dropped:
                    continue
                call = "open" if key not in self._opened else "close" if final else "poll"
                started_at = datetime.now(UTC)
                try:
                    source = self.env.observer(capability.name, name)
                    records = await asyncio.to_thread(source, call)
                except (OSError, ValueError) as exc:
                    LOGGER.warning("observation %r of %r failed: %s", name, capability.name, exc)
                    self._dropped.add(key)
                    continue
                self._opened.add(key)
                observed.extend(
                    Observation(f"{name}.{record.name}", schema, record.payload, started_at)
                    for record in records
                )
        return observed

    async def cancel(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            with self._current():
                await self._teardown(held[1])

    @contextlib.contextmanager
    def _current(self) -> Generator[None]:
        token = current_session_id.set(self.session_id)
        try:
            yield
        finally:
            current_session_id.reset(token)

    async def _teardown(self, gen: AsyncGenerator[Any, Any] | None) -> None:
        if gen is not None:
            try:
                await gen.aclose()
            except Exception:
                LOGGER.exception("task teardown failed in session %s", self.session_id)
        await self.env.end_task()
