from __future__ import annotations

import base64
import logging
from pathlib import PurePosixPath
from typing import Any, Literal, cast

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue

from hud.agents.types import SystemPrompt
from hud.environment.task import HudTask
from hud.runtimes.compose import load_compose
from hud.types.agent import AgentConfig
from hud.types.capability import Action
from hud.types.runtime import RuntimeConfig
from hud.types.task import File, Solution

logger = logging.getLogger("hud.eval")

_SOLUTION_ROOT = PurePosixPath("/solution")


def stored_config(config: RuntimeConfig) -> dict[str, Any]:
    """``config`` as the platform stores it, with its Compose file's contents and location."""
    fields = config.model_dump(mode="json", exclude_unset=True)
    if (project := config.compose) is None:
        return fields
    document, root, contents = project.document, project.root, project.contents
    if contents is None:
        document = document.resolve()
        root = None if root is None else root.resolve()
        contents = load_compose(document).model_dump(mode="json", exclude_none=True)
    compose = {**fields["compose"], "document": contents}
    compose.pop("contents", None)
    if root is not None:
        compose["root"] = {"compose_path": document.relative_to(root).as_posix()}
    return {**fields, "compose": compose}


def _config_from(stored: dict[str, Any]) -> RuntimeConfig:
    if (compose := stored.get("compose")) is None:
        return RuntimeConfig.model_validate(stored)
    project = {**compose, "document": "compose.yaml", "contents": compose["document"]}
    if (root := compose.get("root")) is not None:
        project |= {"document": root["compose_path"], "root": "."}
    return RuntimeConfig.model_validate({**stored, "compose": project})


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


class _StoredStep(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str
    capability: str | None = None
    files: list[_StoredFile] | None = None

    @classmethod
    def of(cls, action: Action) -> _StoredStep:
        if reserved := sorted(cls.model_fields.keys() & action.arguments.keys()):
            raise ValueError(
                f"a solution's {action.protocol} action has arguments named {reserved}, which the "
                "platform's stored steps use for themselves; files belong in Solution.files"
            )
        return cls.model_validate(
            {
                **action.arguments,
                "kind": action.protocol,
                "capability": action.capability,
                "files": [] if action.protocol == "ssh" else None,
            }
        )

    def action(self) -> Action | None:
        arguments = self.model_extra or {}
        if self.files and not any(arguments.values()):
            return None
        return Action(protocol=self.kind, capability=self.capability, arguments=arguments)


class _StoredSolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["solution"] = "solution"
    steps: list[_StoredStep] = []
    answer: str | None = None
    setup_args: dict[str, JsonValue] = {}

    @classmethod
    def of(cls, solution: Solution) -> _StoredSolution:
        steps = [_StoredStep.of(action) for action in solution.actions]
        if solution.files:
            if not steps or steps[0].kind != "ssh":
                steps.insert(0, _StoredStep(kind="ssh"))
            steps[0].files = [_StoredFile.of(file) for file in solution.files]
        return cls(steps=steps, answer=solution.answer)

    def solution(self, slug: str) -> Solution:
        if self.setup_args:
            logger.warning(
                "task %r: dropped its solution's setup_args %s; uploading the task again "
                "removes them from the platform",
                slug,
                self.setup_args,
            )
        files: dict[str, File] = {}
        for file in (stored.file() for step in self.steps for stored in step.files or []):
            if files.setdefault(file.path, file) != file:
                raise ValueError(
                    f"task {slug!r}: its solution's steps stage different files at "
                    f"{file.path!r}; give them different names"
                )
        actions = [action for step in self.steps if (action := step.action()) is not None]
        return Solution(files=list(files.values()), actions=actions, answer=self.answer)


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
            else [_StoredSolution.of(task.solution).model_dump(mode="json", exclude_none=True)],
            verifier=None if task.verifier is None else cls.of(task.verifier),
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
            else _config_from(self.runtime_config),
            solution=_StoredSolution.model_validate(solutions[0]).solution(self.slug)
            if solutions
            else None,
            verifier=None if self.verifier is None else self.verifier.task(),
        )
