from __future__ import annotations

import base64
import binascii
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from hud.agents.types import EnvironmentName
from hud.environment.workspace import SOLUTION_ROOT

if TYPE_CHECKING:
    from .task import Task

SOLUTION_KIND = "solution"
MAX_SOLUTION_BYTES = 1024 * 1024


class SolutionFile(BaseModel):
    """A file an ``SSHStep`` stages under ``SOLUTION_ROOT``; ``path`` is relative to it."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    executable: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or "\\" in self.path:
            raise ValueError(
                f"solution file path {self.path!r} must be relative to {SOLUTION_ROOT}"
            )
        if self.encoding == "base64":
            try:
                base64.b64decode(self.content, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"solution file {self.path!r} is not valid base64") from exc
        return self

    @property
    def data(self) -> bytes:
        """The file's bytes."""
        if self.encoding == "base64":
            return base64.b64decode(self.content)
        return self.content.encode("utf-8")


class SSHStep(BaseModel):
    """Stage ``files`` under ``SOLUTION_ROOT``, then run ``command`` with ``env``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ssh"] = "ssh"
    files: list[SolutionFile] = Field(default_factory=list[SolutionFile])
    command: str | None = Field(default=None, min_length=1)
    env: dict[EnvironmentName, str] = Field(default_factory=dict[str, str])

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.command is None and not self.files:
            raise ValueError("an ssh step needs a command or files to stage")
        if self.command is None and self.env:
            raise ValueError("an ssh step's env needs a command to run with it")
        paths = [PurePosixPath(file.path) for file in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("an ssh step lists a file path twice")
        return self


class MCPStep(BaseModel):
    """Call the MCP tool ``tool`` with ``arguments``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["mcp"] = "mcp"
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


SolutionStep = Annotated[SSHStep | MCPStep, Field(discriminator="kind")]


class Solution(BaseModel):
    """A task's reference solution, stored as a ``validation`` row marked ``"kind": "solution"``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["solution"] = SOLUTION_KIND
    steps: list[SolutionStep] = Field(default_factory=list[SolutionStep])
    answer: str | None = None
    setup_args: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.steps and self.answer is None:
            raise ValueError("a solution needs steps or an answer")
        size = sum(
            len(file.data)
            for step in self.steps
            if isinstance(step, SSHStep)
            for file in step.files
        )
        if size > MAX_SOLUTION_BYTES:
            raise ValueError(
                f"solution files total {size} bytes, over the {MAX_SOLUTION_BYTES}-byte limit "
                "for a solution carried in its task"
            )
        return self

    @property
    def stages_files(self) -> bool:
        """Whether a step stages files under ``SOLUTION_ROOT``."""
        return any(isinstance(step, SSHStep) and step.files for step in self.steps)


def require_solution(task: Task) -> Solution:
    """The task's one ``validation`` row marked ``"kind": "solution"``, parsed.

    Raises ``ValueError`` when the task has none, several, or one that is not a valid solution.
    """
    rows = [
        (index, row)
        for index, row in enumerate(task.validation or [])
        if row.get("kind") == SOLUTION_KIND
    ]
    match rows:
        case []:
            raise ValueError(
                f'task {task.slug!r} has no reference solution: add a validation row with "kind": '
                '"solution" to run it'
            )
        case [(index, row)]:
            try:
                return Solution.model_validate(row)
            except ValidationError as exc:
                raise ValueError(
                    f'task {task.slug!r} validation row {index} is marked "kind": "solution" '
                    f"but is not a valid solution: {exc}"
                ) from None
        case _:
            raise ValueError(f"task {task.slug!r} has {len(rows)} solution rows; a task has one")
