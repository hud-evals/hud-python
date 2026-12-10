"""HUD: tools for building and evaluating AI agents."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .environment.env import Environment, Setup
    from .eval.job import Job
    from .eval.run import Run
    from .eval.task import Task
    from .eval.taskset import Taskset
    from .graders.base import Grade
    from .types import Trace
    from .version import __version__

_LAZY_EXPORTS = {
    "Environment": "hud.environment.env",
    "Grade": "hud.graders.base",
    "Job": "hud.eval.job",
    "Run": "hud.eval.run",
    "Setup": "hud.environment.env",
    "Task": "hud.eval.task",
    "Taskset": "hud.eval.taskset",
    "Trace": "hud.types",
    "__version__": "hud.version",
}

__all__ = [
    "Environment",
    "Grade",
    "Job",
    "Run",
    "Setup",
    "Task",
    "Taskset",
    "Trace",
    "__version__",
]


def __getattr__(name: str) -> object:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'hud' has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
