from __future__ import annotations

import base64
import logging
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, cast

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, ValidationError

from hud.agents.types import SystemPrompt
from hud.capabilities import Command, File, MCPCall
from hud.environment.task import HudTask
from hud.types.agent import AgentConfig
from hud.types.capability import Action
from hud.types.runtime import RuntimeConfig
from hud.types.task import Solution
from hud.utils.validation import validation_problems

logger = logging.getLogger("hud.eval")

_SOLUTION_ROOT = PurePosixPath("/solution")


def stored_config(config: RuntimeConfig) -> dict[str, Any]:
    """``config`` as the platform stores it; its Compose root is the environment's own folder."""
    fields = config.model_dump(mode="json", exclude_unset=True)
    if config.compose is not None:
        fields["compose"] = config.compose.model_dump(mode="json", exclude={"root"})
    return fields


def _config_from(stored: dict[str, Any], slug: str) -> RuntimeConfig:
    if (compose := stored.get("compose")) is None:
        return RuntimeConfig.model_validate(stored)
    if "document" in compose:
        if (root := compose.get("root")) is None:
            raise ValueError(
                f"task {slug!r} holds a copy of its Compose file and not where the file is; "
                "upload the task again from its source with hud sync tasks"
            )
        compose = {
            "file": root["compose_path"],
            "service_access": bool(compose.get("service_access")),
        }
    return RuntimeConfig.model_validate({**stored, "compose": {"root": ".", **compose}})


class _StoredFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    executable: bool = False

    @classmethod
    def of(cls, file: File) -> _StoredFile:
        path = PurePosixPath(file.path)
        if not path.is_relative_to(_SOLUTION_ROOT) or ".." in path.parts:
            raise ValueError(
                f"solution file {file.path!r} is outside {_SOLUTION_ROOT}, the only folder the "
                "platform stores solution files for; put it there and copy it with a command"
            )
        try:
            content, encoding = file.content.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            content, encoding = base64.b64encode(file.content).decode("ascii"), "base64"
        return cls(
            path=path.relative_to(_SOLUTION_ROOT).as_posix(),
            content=content,
            encoding=encoding,
            executable=file.executable,
        )

    def file(self) -> File:
        return File(
            path=(_SOLUTION_ROOT / self.path).as_posix(),
            content=base64.b64decode(self.content)
            if self.encoding == "base64"
            else self.content.encode("utf-8"),
            executable=self.executable,
        )


class _StoredCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["ssh"] = "ssh"
    capability: str | None = None
    files: list[_StoredFile] = []
    command: str | None = None
    env: dict[str, str] = {}

    def action(self) -> Action:
        return Command(
            capability=self.capability,
            files=[file.file() for file in self.files],
            command=self.command or "",
            env=self.env,
        )


class _StoredCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["mcp"] = "mcp"
    capability: str | None = None
    tool: str
    arguments: dict[str, JsonValue] = {}

    def action(self) -> Action:
        return MCPCall(capability=self.capability, name=self.tool, arguments=self.arguments)


def _stored(action: Command | MCPCall) -> _StoredCommand | _StoredCall:
    match action:
        case Command():
            return _StoredCommand(
                capability=action.capability,
                files=[_StoredFile.of(file) for file in action.files],
                command=action.command or None,
                env=action.env,
            )
        case MCPCall():
            return _StoredCall(
                capability=action.capability, tool=action.name, arguments=action.arguments
            )


class _StoredSolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["solution"] = "solution"
    steps: list[_StoredCommand | _StoredCall] = []
    answer: str | None = None
    setup_args: dict[str, JsonValue] = {}

    @classmethod
    def of(cls, solution: Solution, slug: str) -> _StoredSolution:
        try:
            runnable = Solution[
                Annotated[Command | MCPCall, Field(discriminator="protocol")]
            ].model_validate_json(solution.model_dump_json())
        except ValidationError as exc:
            raise ValueError(
                f"the hosted oracle cannot run task {slug!r}'s solution: {validation_problems(exc)}"
            ) from exc
        return cls(steps=[_stored(action) for action in runnable.actions], answer=runnable.answer)

    def solution(self, slug: str) -> Solution:
        if self.setup_args:
            logger.warning(
                "task %r: dropped its solution's setup_args %s; uploading the task again "
                "removes them from the platform",
                slug,
                self.setup_args,
            )
        return Solution(actions=[step.action() for step in self.steps], answer=self.answer)


class PlatformRow(BaseModel):
    """A HUD row as the platform's task fields carry it, with ``metadata`` as ``columns``."""

    env: str
    id: str = Field(validation_alias=AliasChoices("id", "scenario"))
    slug: str = Field(validation_alias=AliasChoices("slug", "name"))
    args: dict[str, Any] = {}
    agent_config: dict[str, JsonValue] | None = None
    columns: dict[str, JsonValue] | None = None
    runtime_config: dict[str, Any] | None = None
    validation: list[dict[str, JsonValue]] | None = None
    verifier: PlatformRow | None = None

    @classmethod
    def of(cls, task: HudTask) -> PlatformRow:
        """``task`` in the platform's fields; its solution is its one ``validation`` entry."""
        settings: dict[str, JsonValue] = {}
        if task.agent_config is not None:
            settings = task.agent_config.model_dump(mode="json", exclude_unset=True)
        if prompt := settings.get("system_prompt"):
            settings["system_prompt"] = SystemPrompt.model_validate(prompt).model_dump()
        if task.timeout is not None:
            settings["timeout_seconds"] = task.timeout
        return cls(
            env=task.env,
            id=task.id,
            slug=task.slug,
            args=task.args,
            agent_config=settings or None,
            columns=task.metadata or None,
            runtime_config=None
            if task.runtime_config is None
            else stored_config(task.runtime_config),
            validation=None
            if task.solution is None
            else [
                _StoredSolution.of(task.solution, task.slug).model_dump(
                    mode="json", exclude_none=True
                )
            ],
            verifier=None if task.verifier is None else cls.of(task.verifier),
        )

    @property
    def copies_compose_file(self) -> bool:
        """Whether an earlier release stored this row, with its Compose file's contents."""
        compose = (self.runtime_config or {}).get("compose") or {}
        return "document" in compose or (
            self.verifier is not None and self.verifier.copies_compose_file
        )

    def task(self) -> HudTask:
        """The row as a ``HudTask``, without what a task has no field for."""
        validation = self.validation or []
        solutions = [entry for entry in validation if entry.get("kind") == "solution"]
        if dropped := len(validation) - len(solutions):
            logger.warning(
                "task %r: dropped %d validation entries that are not a solution", self.slug, dropped
            )
        if len(solutions) > 1:
            raise ValueError(
                f"task {self.slug!r} has {len(solutions)} solution rows; a task has one"
            )
        settings = {**(self.agent_config or {})}
        timeout = settings.pop("timeout_seconds", None)
        if settings.get("system_prompt") == "":
            del settings["system_prompt"]
        return HudTask(
            env=self.env,
            id=self.id,
            slug=self.slug,
            args=self.args,
            timeout=cast("float | None", timeout),
            agent_config=AgentConfig.model_validate(settings) if settings else None,
            metadata=self.columns or {},
            runtime_config=None
            if self.runtime_config is None
            else _config_from(self.runtime_config, self.slug),
            solution=_StoredSolution.model_validate(solutions[0]).solution(self.slug)
            if solutions
            else None,
            verifier=None if self.verifier is None else self.verifier.task(),
        )
