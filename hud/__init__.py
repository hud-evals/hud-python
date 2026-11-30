"""HUD: tools for building and evaluating AI agents."""

from __future__ import annotations

from typing import Any

from .environment.env import Environment
from .eval.job import Job
from .eval.run import Run
from .eval.task import Task
from .eval.taskset import Taskset
from .graders.base import Grade
from .types import Trace
from .utils.deprecation import (
    RUNTIME_NAMES,
    TRAINING_REPLACEMENT,
    moved_to,
    resolve_retired,
    served_from,
)
from .version import __version__

__all__ = [
    "Environment",
    "Grade",
    "Job",
    "Run",
    "Task",
    "Taskset",
    "Trace",
    "__version__",
]

_RETIRED = {
    **moved_to(
        "hud.runtime",
        *(
            name
            for name in RUNTIME_NAMES
            if name not in {"DockerBindMount", "ModalRuntime", "Provider", "Shared"}
        ),
    ),
    **moved_to("hud.capabilities", "Connection"),
    **served_from(
        "hud.clients.client", "connect", instead="import it from `hud.environment.client` there"
    ),
    **moved_to("hud.cli.tasksets", "SyncPlan"),
    **moved_to("hud.telemetry", "instrument"),
    **served_from("hud.train.client", "TrainingClient", instead=TRAINING_REPLACEMENT),
}


def __getattr__(name: str) -> Any:
    return resolve_retired(__name__, name, _RETIRED)
