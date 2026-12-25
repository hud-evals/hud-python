from __future__ import annotations

import logging
from typing import Any, cast

from pydantic import AliasChoices, BaseModel, Field, JsonValue

from hud.agents.types import SystemPrompt
from hud.environment.task import HudTask
from hud.runtimes.compose import load_compose
from hud.types.agent import AgentConfig
from hud.types.runtime import RuntimeConfig
from hud.types.solution import Solution

logger = logging.getLogger("hud.eval")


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
            validation=None if task.solution is None else [task.solution.model_dump(mode="json")],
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
            solution=Solution.model_validate(solutions[0]) if solutions else None,
            verifier=None if self.verifier is None else self.verifier.task(),
        )
