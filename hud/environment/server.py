from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from functools import partial
from typing import TYPE_CHECKING, Any, final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)

from hud.runtimes.serve import PORT_ANNOUNCEMENT
from hud.types.grade import Grade
from hud.types.task import Setup
from hud.utils.validation import validation_problems

from .session import EngineServer
from .wire import HudProtocolError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from .env import Environment, TaskTemplate

LOGGER = logging.getLogger("hud.environment.server")


class Answer[T](BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: T = Field(description="The parsed structured answer")
    raw: str = Field(default="", description="Original answer string before parsing")


@final
class _TaskEntry(BaseModel):
    id: str
    description: str | None
    args: dict[str, Any]
    input: dict[str, Any] | None = None
    returns: dict[str, Any] | None = None


@final
class _CapabilityEntry(BaseModel):
    name: str
    protocol: str
    observations: dict[str, str]


@final
class _Manifest(BaseModel):
    tasks: list[_TaskEntry]
    capabilities: list[_CapabilityEntry]


def _task_entry(task: TaskTemplate[Any]) -> _TaskEntry:
    fields: dict[str, Any] = {}
    allow_additional = False
    for name, param in task.sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            allow_additional = True
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        annotation = Any if param.annotation is inspect.Parameter.empty else param.annotation
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (annotation, default)
    args = create_model("TaskArgs", **fields).model_json_schema()
    args.pop("title", None)
    args["additionalProperties"] = allow_additional
    declared = {
        key: TypeAdapter(typ).json_schema()
        for key, typ in (("input", task.input_type), ("returns", task.return_type))
        if typ is not None
    }
    return _TaskEntry(id=task.id, description=task.description, args=args, **declared)


def _manifest(env: Environment) -> _Manifest:
    return _Manifest(
        tasks=[_task_entry(task) for task in env.tasks.values()],
        capabilities=[
            _CapabilityEntry(name=c.name, protocol=c.protocol, observations=c.observations)
            for c in env.capabilities
        ],
    )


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


async def _run(
    env: Environment, task_id: str, args: dict[str, Any]
) -> AsyncGenerator[Setup | Grade, Any]:
    task = env.tasks.get(task_id)
    if task is None:
        raise HudProtocolError(f"unknown task: {task_id!r}")
    try:
        task.sig.bind(**args)
    except TypeError as exc:
        raise TypeError(f"task {task.id!r}: bad args {sorted(args)}: {exc}") from exc
    gen = task.func(**_coerce_args(task.sig, args))
    try:
        await env.open_session()
        first = await anext(gen)
        if not isinstance(first, Setup | str | list):
            raise TypeError(
                f"task {task.id!r} first yielded {type(first).__name__}; yield a "
                "`hud.Setup`, a string, or a list of `PromptMessage`"
            )
        setup = first if isinstance(first, Setup) else Setup(first)
        run = {capability.name: capability for capability in setup.capabilities}
        held = [run.pop(capability.name, capability) for capability in env.capabilities]
        answer = yield Setup(setup.prompt, capabilities=[*held, *run.values()])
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
        try:
            evaluation = await gen.asend(answer)
        except StopAsyncIteration:
            raise ValueError(f"task {task.id!r} ended without yielding a reward") from None
        if isinstance(evaluation, (int, float)):
            evaluation = {"score": float(evaluation)}
        try:
            grade = Grade.model_validate(evaluation, by_name=False)
        except ValidationError as exc:
            raise ValueError(f"task {task.id!r} graded with {validation_problems(exc)}") from exc
        yield grade
    finally:
        try:
            await gen.aclose()
        except Exception:
            LOGGER.exception("task %r teardown failed", task.id)
        await env.end_task()


@contextlib.asynccontextmanager
async def bind(
    env: Environment, host: str = "127.0.0.1", port: int = 0
) -> AsyncGenerator[asyncio.Server]:
    """Accept control connections for the started ``env`` until the block exits."""
    engine = EngineServer(
        partial(_run, env),
        manifest=partial(_manifest, env),
        capabilities=lambda: env.capabilities,
        observer=env.observer,
    )
    async with engine.bind(host, port) as server:
        sock = server.sockets[0].getsockname()
        LOGGER.info("env %r bound on %s:%s", env.name, sock[0], sock[1])
        yield server


async def serve(env: Environment, host: str = "127.0.0.1", port: int = 0) -> None:
    """Start ``env``'s daemons and serve its control channel until cancelled."""
    async with env.serve(host=host, port=port) as bound:
        print(f"{PORT_ANNOUNCEMENT}{bound}", flush=True)  # noqa: T201
        await asyncio.Event().wait()
