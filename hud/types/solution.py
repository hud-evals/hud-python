from __future__ import annotations

import base64
import binascii
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

ShellVariableName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


class SolutionFile(BaseModel):
    """A file an ``SSHStep`` stages under ``/solution``; ``path`` is relative to it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    executable: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or "\\" in self.path:
            raise ValueError(f"solution file path {self.path!r} must be relative to /solution")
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
    """Stage ``files`` under ``/solution``, then run ``command`` with ``env``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["ssh"] = "ssh"
    files: list[SolutionFile] = Field(default_factory=list[SolutionFile])
    command: str | None = Field(default=None, min_length=1)
    env: dict[ShellVariableName, str] = Field(default_factory=dict[str, str])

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

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["mcp"] = "mcp"
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class Solution(BaseModel):
    """A task's reference solution: steps that solve it, the answer to submit, or both."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["solution"] = "solution"
    steps: list[Annotated[SSHStep | MCPStep, Field(discriminator="kind")]] = Field(
        default_factory=list[SSHStep | MCPStep]
    )
    answer: str | None = None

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
        if size > 1024 * 1024:
            raise ValueError(
                f"solution files total {size} bytes, over the 1 MiB limit "
                "for a solution carried in its task"
            )
        return self
