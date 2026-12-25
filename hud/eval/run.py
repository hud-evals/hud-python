"""The live handle an agent drives, and the rollout that grades it into a trace."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import traceback
import uuid
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from pydantic import ValidationError

from hud.agents.cli import CLIAgent
from hud.agents.oracle import OracleAgent
from hud.agents.types import AgentConfig
from hud.capabilities.connection import Connection
from hud.clients.client import HudProtocolError, connect
from hud.graders.base import Grade, grade_problems
from hud.runtime.core import resolve_runtime_config
from hud.settings import settings
from hud.telemetry.context import (
    TraceGrant,
    get_current_trace_id,
    get_mcp_trace_id,
    get_trace_headers,
    set_trace_context,
)
from hud.telemetry.exporter import export
from hud.telemetry.span import normalize_trace_id
from hud.types import PromptMessage, Step, TaskCall, TextContent, Trace
from hud.utils.deprecation import DeprecatedAttribute, warn_deprecated, warn_outside_hud
from hud.utils.gateway import routes_to_gateway
from hud.utils.time import now_iso

from .file_tracking import file_tracking_observer
from .job import job_enter, trace_enter, trace_exit
from .solution import require_solution

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import TracebackType

    from hud.agents.base import Agent
    from hud.clients.client import HudClient
    from hud.runtime.core import Provider, RuntimeConfig
    from hud.utils.serialization import JsonObject

    from .task import Task

logger = logging.getLogger("hud.eval.run")


def validate_rollout_timeouts(
    task: Task,
    agent: Agent,
    rollout_timeout: float | None,
    *,
    actor_runtime_config: RuntimeConfig | None,
    verifier_runtime_config: RuntimeConfig | None,
) -> float | None:
    """Validate configured phase limits and return the effective agent timeout."""
    agent_timeout = agent.config.timeout_seconds
    if task.agent_config is not None:
        agent_timeout = task.agent_config.get("timeout_seconds", agent_timeout)

    actor_limits = actor_runtime_config.limits if actor_runtime_config is not None else None
    actor_run_timeout = actor_limits.run_timeout_s if actor_limits is not None else None
    if (
        agent_timeout is not None
        and actor_run_timeout is not None
        and agent_timeout >= actor_run_timeout
    ):
        raise ValueError(
            f"agent timeout ({agent_timeout:g}s) must be less than "
            f"runtime_config.limits.run_timeout_s ({actor_run_timeout}s)"
        )

    if rollout_timeout is None:
        return agent_timeout
    if rollout_timeout <= 0:
        raise ValueError("rollout_timeout must be greater than 0")

    if agent_timeout is not None and agent_timeout >= rollout_timeout:
        raise ValueError(
            f"agent timeout ({agent_timeout:g}s) must be less than "
            f"rollout_timeout ({rollout_timeout:g}s)"
        )

    configs = (("actor", actor_runtime_config), ("verifier", verifier_runtime_config))
    for phase, config in configs:
        if config is None or config.limits is None:
            continue
        for limit_name in ("startup_timeout_s", "run_timeout_s"):
            value = getattr(config.limits, limit_name)
            if value is not None and value >= rollout_timeout:
                raise ValueError(
                    f"{phase} runtime_config.limits.{limit_name} ({value}s) must be less than "
                    f"rollout_timeout ({rollout_timeout:g}s)"
                )
    return agent_timeout


def parent_trace(trace_id: str) -> uuid.UUID | None:
    """The ambient trace a rollout of ``trace_id`` runs inside.

    ``None`` when there is no ambient trace, it is ``trace_id`` itself, or it is not
    a UUID (the platform keys traces by UUID).
    """
    ambient = get_current_trace_id() or get_mcp_trace_id()
    if ambient is None or normalize_trace_id(ambient) == normalize_trace_id(trace_id):
        return None
    try:
        return uuid.UUID(ambient)
    except ValueError:
        return None


def _prompt_messages(item: Any) -> list[PromptMessage]:
    # Lossy by design: the verbatim prompt stays on the setup task step. A
    # PromptMessage holds one content block, so a multi-block turn becomes one
    # message per block.
    if isinstance(item, PromptMessage):
        return [item]
    if not isinstance(item, dict):
        item = {"content": str(item)}
    raw_role = item.get("role")
    role: Literal["user", "assistant"] = "assistant" if raw_role == "assistant" else "user"
    content = item.get("content")
    if isinstance(content, str):
        return [
            PromptMessage(
                role=role,
                content=TextContent(type="text", text=content),
            )
        ]
    blocks = content if isinstance(content, list) else [content]
    return [
        PromptMessage.model_validate({**item, "role": role, "content": block}) for block in blocks
    ]


def _episode_bindings(started: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = started.get("bindings")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(v, dict) for v in raw.values()):
        raise TypeError(
            f"task start frame 'bindings' must map capability name -> object, got {raw!r}"
        )
    return cast("dict[str, dict[str, Any]]", raw)


# Released env servers forward a dict yield with only the score checked; per field, how
# to spot a mistyped value and how those servers read it.
_LOOSE_GRADE_FIELDS: dict[str, tuple[Callable[[Any], bool], Callable[[Any], Any]]] = {
    "score": (lambda v: isinstance(v, bool), float),
    "done": (lambda v: not isinstance(v, bool), bool),
    "isError": (lambda v: not isinstance(v, bool), bool),
    "content": (lambda v: not isinstance(v, str | None), lambda _: None),
    "info": (lambda v: not isinstance(v, dict), lambda _: {}),
    "subscores": (lambda v: not isinstance(v, list | None), lambda _: None),
}


def parse_grade(frame: dict[str, Any]) -> Grade:
    """A ``tasks.grade`` frame as a ``Grade``.

    A boolean ``score``, or a mistyped ``done``, ``isError``, ``content``, ``info`` or
    ``subscores``, is read as released SDKs read it, with a warning; hud v0.7.0 rejects it.
    """
    warn_outside_hud(
        "`hud.eval.run.parse_grade`", "validate the frame with `Grade.model_validate(frame)` there"
    )
    if "score" not in frame:
        raise HudProtocolError(
            -32603, f"tasks.grade: a grade frame needs a 'score', got keys {sorted(frame)}"
        )
    frame = dict(frame)
    for field, (mistyped, read_as) in _LOOSE_GRADE_FIELDS.items():
        if field in frame and mistyped(frame[field]):
            value = frame[field]
            frame[field] = read_as(value)
            warn_deprecated(
                f"A `tasks.grade` frame whose field {field!r} is {value!r} (read as "
                f"{frame[field]!r})",
                "yield a `hud.Grade` from the task so the frame is typed",
                change="will be an error",
            )
    try:
        return Grade.model_validate(frame, by_name=False)
    except ValidationError as exc:
        raise HudProtocolError(-32603, f"tasks.grade: {grade_problems(exc)}") from exc


def export_step(trace_id: str, step: Step[Any]) -> None:
    """Export ``step`` as a span of the trace ``trace_id``, for steps recorded outside a run."""
    export(
        trace_id,
        name=f"step.{step.source}",
        schema=step.schema_tag,
        payload=cast("JsonObject", step.model_dump(mode="json", exclude_none=True)),
        started_at=step.started_at,
        ended_at=step.ended_at,
        error=step.error,
    )


_CALL_PROMPT = (
    "declare `prompt: str` or `prompt: list[PromptMessage]` on the agent's `__call__` there"
)
_RUN_CONNECTIONS = (
    "a CLI agent passes its own `Connection` to `SSHClient.create_process(connections=)` there"
)


class Run:
    """The live handle an agent drives for one task; its ``trace`` is graded on exit.

    hud v0.7.0 keeps only ``trace`` and ``record``; the other members, and building a
    ``Run`` yourself, warn when code outside ``hud`` uses them.
    """

    prompt = DeprecatedAttribute[str | list[Any] | None](_CALL_PROMPT)
    bindings = DeprecatedAttribute[dict[str, dict[str, Any]]](
        "it has no replacement; a run's capabilities arrive as `__call__` parameters with "
        "their params refined there"
    )
    runtime_config = DeprecatedAttribute["RuntimeConfig | None"]("it has no replacement")
    connections = DeprecatedAttribute[dict[str, Connection]](_RUN_CONNECTIONS)

    def __init__(
        self,
        client: HudClient | None,
        task_id: str,
        args: dict[str, Any],
        *,
        best_effort_grade: bool = False,
        runtime_config: RuntimeConfig | None = None,
        connections: Sequence[Connection] = (),
    ) -> None:
        warn_outside_hud(
            "Building a `Run` to drive a task",
            "run tasks with `Task.run` or `rollout`, which build the run there",
        )
        self._client = client
        self._task_id = task_id
        self._args = args
        self._best_effort_grade = best_effort_grade
        self._runtime_config = runtime_config
        self._connections = {connection.name: connection for connection in connections}
        self._prompt: str | list[Any] | None = None
        # Episode-scoped connection data (a slot token, a per-episode url) refining the
        # manifest's env-lifetime bindings.
        self._bindings: dict[str, dict[str, Any]] = {}
        self.trace = Trace()

    @property
    def client(self) -> HudClient:
        warn_outside_hud(
            "`Run.client`",
            "declare `Capability[XClient]` parameters on the agent's `__call__` and open each "
            "with `XClient.open(cap)` there",
        )
        if self._client is None:
            raise RuntimeError("this run has no live client")
        return self._client

    @property
    def task_id(self) -> str:
        warn_outside_hud("`Run.task_id`", "it has no replacement")
        return self._task_id

    @property
    def prompt_messages(self) -> list[PromptMessage]:
        warn_outside_hud(
            "`Run.prompt_messages`",
            "declare `prompt: list[PromptMessage]` on the agent's `__call__` there",
        )
        if self._prompt is None or isinstance(self._prompt, str):
            return _prompt_messages({"content": self._prompt or ""})
        return [message for item in self._prompt for message in _prompt_messages(item)]

    @property
    def prompt_text(self) -> str:
        """The prompt's text turns joined by blank lines; images and resources are dropped."""
        warn_outside_hud(
            "`Run.prompt_text`", "declare `prompt: str` on the agent's `__call__` there"
        )
        return self.trace.prompt_text or ""

    def record(self, step: Step) -> None:
        """Append ``step`` to the trace and export it under the trace's id.

        A run built without ``rollout`` has no trace id and records in memory only.
        """
        self.trace.record(step)
        if self.trace.trace_id is not None:
            export_step(self.trace.trace_id, step)

    async def __aenter__(self) -> Self:
        started_at = now_iso()
        started = await self.client.start_task(self._task_id, self._args)
        self._prompt = started.get("prompt")
        self._bindings = _episode_bindings(started)
        self.record(
            Step(
                source="task",
                task_call=TaskCall(
                    phase="setup",
                    name=self._task_id,
                    arguments=self._args,
                    result=started,
                ),
                started_at=started_at,
            ),
        )
        if self._prompt is not None:
            self.record(Step(source="user", messages=self.prompt_messages))
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        # Cancellation isn't a gradable outcome: tear down without grading.
        if exc_type is not None and issubclass(
            exc_type, asyncio.CancelledError | KeyboardInterrupt
        ):
            self.trace.status = "error" if self.trace.stop_reason == "timeout" else "cancelled"
            with contextlib.suppress(Exception):
                await self.client.cancel()
            return False

        answer: dict[str, Any] = {"answer": self.trace.content}
        started_at = now_iso()

        if exc_type is not None:
            self.trace.status = "error"

        try:
            evaluation = await self.client.grade(answer)
            grade = parse_grade(evaluation)
        except Exception as grade_exc:
            if exc_type is None and not self._best_effort_grade:
                raise
            detail = "".join(traceback.format_exception_only(grade_exc)).strip()
            logger.warning("best-effort grade failed: %s", detail)
            self.trace.grade = Grade(content=detail, is_error=True, answer=self.trace.content)
            self.trace.status = "error"
            self.record(Step(source="system", error=f"[grading] {detail}"))
            return False

        self.trace.grade = grade
        self.record(
            Step(
                source="task",
                task_call=TaskCall(
                    phase="evaluate",
                    name=self._task_id,
                    arguments=answer,
                    result=evaluation,
                ),
                started_at=started_at,
                error=grade.content if grade.is_error else None,
            ),
        )
        if self.trace.status is None:
            self.trace.status = "completed"
        return False


def _gateway_relay(
    agent: Agent, client: HudClient, connections: Sequence[Connection]
) -> list[Connection]:
    """The ``inference`` connection a gateway-routed ``CLIAgent`` reaches the HUD gateway through.

    It holds ``HUD_API_KEY`` outside the agent's sandbox. Empty unless an API key is set,
    the session has exactly one ``ssh`` binding that supports process connections, and
    ``connections`` has no ``inference`` entry.
    """
    if not isinstance(agent, CLIAgent) or not routes_to_gateway(
        agent.provider, gateway=agent.config.gateway
    ):
        return []
    assert client.manifest is not None
    shells = [
        binding
        for binding in client.manifest.bindings
        if binding.protocol.partition("/")[0] == "ssh" and binding.params.get("process_connections")
    ]
    if not settings.api_key or len(shells) != 1 or any(c.name == "inference" for c in connections):
        return []
    return [
        Connection(
            name="inference",
            capability=shells[0].name,
            url=settings.hud_gateway_url,
            headers={"Authorization": f"Bearer {settings.api_key}", **get_trace_headers()},
        )
    ]


def _trace_grant(client: HudClient, trace_id: str) -> TraceGrant | None:
    """The grant that lets the env upload its own spans to ``trace_id``.

    ``None`` unless reporting is on and a binding of the session declares ``telemetry``.
    """
    assert client.manifest is not None
    api_key = settings.api_key
    if not settings.telemetry_enabled or not api_key:
        return None
    if not any(binding.params.get("telemetry") for binding in client.manifest.bindings):
        return None
    return TraceGrant(id=trace_id, token=api_key)


async def _verify(
    run: Run,
    client: HudClient,
    task: Task,
    actor_result: dict[str, Any],
) -> None:
    """Run an agent-less verifier task and make its evaluation authoritative."""
    started_at = now_iso()
    started = await client.start_task(task.id, task.args)
    run.record(
        Step(
            source="task",
            task_call=TaskCall(
                phase="setup",
                name=task.id,
                arguments=task.args,
                result=started,
            ),
            started_at=started_at,
        )
    )

    answer = {"answer": actor_result}
    started_at = now_iso()
    evaluation = await client.grade(answer)
    grade = run.trace.grade = parse_grade(evaluation)
    run.record(
        Step(
            source="task",
            task_call=TaskCall(
                phase="evaluate",
                name=task.id,
                arguments=answer,
                result=evaluation,
            ),
            started_at=started_at,
            error=grade.content if grade.is_error else None,
        )
    )


async def rollout(
    task: Task,
    agent: Agent,
    *,
    runtime: Provider,
    job_id: str | None = None,
    group_id: str | None = None,
    trace_id: str | None = None,
    rollout_timeout: float | None = None,
    connections: Sequence[Connection] = (),
) -> Trace:
    """Drive ``agent`` through ``task`` on ``runtime`` and return the graded trace.

    Failures come back on the trace instead of raising: one before the run is
    live yields ``Trace.failed``; one mid-run keeps the partial trace,
    errored and graded best-effort. ``rollout_timeout`` bounds everything
    through grading; on expiry the env's task is cancelled.
    """
    if connections:
        warn_outside_hud("`rollout(connections=...)`", _RUN_CONNECTIONS)
    actor_runtime_config = resolve_runtime_config(runtime, task)
    agent_timeout = validate_rollout_timeouts(
        task,
        agent,
        rollout_timeout,
        actor_runtime_config=actor_runtime_config,
        verifier_runtime_config=(
            resolve_runtime_config(runtime, task.verifier) if task.verifier is not None else None
        ),
    )
    if job_id is None:  # every trace reports under a job; a lone rollout is a job of one
        job_id = uuid.uuid4().hex
        await job_enter(job_id, name=task.id, group=1)
    trace_id = trace_id or uuid.uuid4().hex
    parent = parent_trace(trace_id)
    parent_trace_id = parent.hex if parent is not None else None
    config = getattr(agent, "config", None)
    agent_model = config.model if isinstance(config, AgentConfig) else None
    started_at = now_iso()
    with set_trace_context(trace_id, parent_trace_id=parent_trace_id):
        await trace_enter(
            trace_id,
            job_id=job_id,
            group_id=group_id,
            task_slug=task.slug,
            model=agent_model,
            parent_trace_id=parent_trace_id,
        )
        run: Run | None = None
        failed: Trace | None = None
        cancellation: asyncio.CancelledError | None = None
        _phase = "provisioning"
        rollout_expired = False

        client: HudClient | None = None

        async def _drive() -> None:
            nonlocal client, run, _phase
            actor_result: dict[str, Any] = {}
            actor_session_id: str | None = None
            verifier = task.verifier
            shared_verifier = task.shares_verifier_runtime
            async with contextlib.AsyncExitStack() as scope:
                actor = contextlib.AsyncExitStack()
                await actor.__aenter__()

                async def close_actor() -> None:
                    cleanup = asyncio.create_task(actor.aclose())
                    cleanup.add_done_callback(_consume_task_result)
                    await asyncio.shield(cleanup)

                scope.push_async_callback(close_actor)
                solution = require_solution(task) if isinstance(agent, OracleAgent) else None
                arguments = {"solution": solution} if solution is not None else {}
                task_args = (
                    {**task.args, **solution.setup_args} if solution is not None else task.args
                )
                addr = await actor.enter_async_context(runtime(task))
                if (
                    verifier is not None
                    and not shared_verifier
                    and verifier.env == task.env
                    and not addr.transports_sessions
                ):
                    logger.warning(
                        "verifier runtime_config ignored: %s cannot transport the actor's "
                        "session, so the verifier runs beside the actor",
                        type(addr).__name__,
                    )
                    shared_verifier = True
                _phase = "starting task"
                async with connect(addr) as actor_client:
                    client = actor_client
                    bound = [*connections, *_gateway_relay(agent, actor_client, connections)]
                    grant = _trace_grant(actor_client, trace_id)
                    if bound or grant:
                        await actor_client.bind(bound, trace=grant)
                    live = Run(
                        actor_client,
                        task.id,
                        task_args,
                        best_effort_grade=task.verifier is not None,
                        runtime_config=addr.config or actor_runtime_config,
                        connections=bound,
                    )
                    live.trace.trace_id = trace_id
                    live.trace.runtime = addr.url
                    async with live:
                        run = live  # set once live; earlier failures yield Trace.failed
                        _phase = "agent loop"
                        try:
                            try:
                                async with file_tracking_observer(actor_client, trace_id):
                                    if agent_timeout is None:
                                        await agent(run, **arguments)
                                    else:
                                        deadline = asyncio.timeout(agent_timeout)
                                        try:
                                            async with deadline:
                                                await agent(run, **arguments)
                                        except TimeoutError:
                                            if not deadline.expired():
                                                raise
                                            detail = f"agent timed out after {agent_timeout:g}s"
                                            logger.warning(detail)
                                            run.trace.status = "error"
                                            run.trace.stop_reason = "timeout"
                                            run.record(Step(source="system", error=detail))
                            except Exception as exc:
                                if task.verifier is None:
                                    raise
                                detail = "".join(traceback.format_exception_only(exc)).strip()
                                logger.warning("rollout failed mid-run (%s): %s", _phase, detail)
                                run.trace.status = "error"
                                run.record(Step(source="system", error=f"[{_phase}] {detail}"))
                        finally:
                            run.connections.clear()
                        _phase = "grading"

                    if verifier is not None:
                        actor_result = live.trace.grade.model_dump(mode="json")
                        assert actor_client.manifest is not None
                        actor_session_id = actor_client.manifest.session_id
                        # The verifier is authoritative: no actor grade survives its failure.
                        live.trace.grade = Grade.ungraded()
                    if shared_verifier:
                        assert verifier is not None
                        _phase = "verifying"
                        await _verify(live, actor_client, verifier, actor_result)
                        _phase = "cleanup"
                        return

                if rollout_expired:
                    return
                if verifier is None:
                    _phase = "actor cleanup"
                    await actor.aclose()
                    _phase = "cleanup"
                    return

                assert actor_session_id is not None
                _phase = "snapshotting actor"
                async with addr.snapshot_session(actor_session_id) as archive:
                    _phase = "actor cleanup"
                    await actor.aclose()
                    client = None
                    if rollout_expired:
                        return
                    _phase = "provisioning verifier"
                    verifier_addr = await scope.enter_async_context(runtime(verifier))
                    verifier_client = await scope.enter_async_context(connect(verifier_addr))
                    if archive is not None:
                        assert verifier_client.manifest is not None
                        await verifier_addr.restore_session(
                            verifier_client.manifest.session_id,
                            archive,
                        )
                    if (grant := _trace_grant(verifier_client, trace_id)) is not None:
                        await verifier_client.bind((), trace=grant)
                    client = verifier_client
                    _phase = "verifying"
                    await _verify(live, verifier_client, verifier, actor_result)
                _phase = "cleanup"

        driver = asyncio.create_task(_drive())
        try:
            # Unlike awaiting it, asyncio.wait leaves the driver running if this task is cancelled.
            done, _ = await asyncio.wait({driver}, timeout=rollout_timeout)
            if done:
                await driver
            else:
                rollout_expired = True
                phase = _phase
                if run is not None:
                    run.trace.stop_reason = "timeout"
                if client is not None:
                    await client.abandon_task()
                if phase not in {"actor cleanup", "cleanup"}:
                    driver.cancel()
                driver.add_done_callback(_consume_task_result)
                detail = f"rollout timed out after {rollout_timeout:g}s during {phase}"
                logger.warning(detail)
                if run is None:
                    failed = Trace.failed(detail)
                    failed.stop_reason = "timeout"
                else:
                    run.trace.status = "error"
                    run.record(Step(source="system", error=detail))
                    run.trace.stop_reason = "timeout"
        except asyncio.CancelledError as cancel:
            if client is not None:
                await client.abandon_task()
            driver.cancel()
            driver.add_done_callback(_consume_task_result)
            cancellation = cancel
            if run is None:
                failed = Trace.failed(f"[{_phase}] cancelled")
                failed.status = "cancelled"
            else:
                run.trace.status = "cancelled"
        except Exception as exc:
            # Unlike str(exc), this keeps the __notes__ providers attach (e.g. env output).
            detail = "".join(traceback.format_exception_only(exc)).strip()
            if run is None:
                # No run exists yet, so this log is the only place the traceback survives.
                logger.warning(
                    "rollout failed before launch (%s): %s", _phase, detail, exc_info=True
                )
                failed = Trace.failed(f"[{_phase}] {detail}")
            else:
                logger.warning("rollout failed mid-run (%s): %s", _phase, detail)
                run.trace.status = "error"
                run.record(Step(source="system", error=f"[{_phase}] {detail}"))
        if run is not None:
            run.connections.clear()
            trace = run.trace
        else:
            assert failed is not None
            trace = failed
        trace.trace_id = trace_id
        trace.job_id = job_id
        trace.group_id = group_id
        trace.slug = task.slug
        exit_trace = trace_exit(
            trace, model=agent_model, parent_trace_id=parent_trace_id, started_at=started_at
        )
        if cancellation is not None:
            # The platform still closes the trace; a hung report must not hold the cancel.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(exit_trace, timeout=5.0)
            raise cancellation
        await exit_trace
    return trace


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    with contextlib.suppress(asyncio.CancelledError, Exception):
        task.result()
