from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .compose import ComposeProject, DockerBindMount
    from .core import (
        Provider,
        Runtime,
        RuntimeConfig,
        RuntimeGPU,
        RuntimeLimits,
        RuntimeResources,
        RuntimeTPU,
        Shared,
    )
    from .docker import DockerEndpoint, DockerRuntime
    from .hosted import HostedRuntime
    from .hud import HUDRuntime
    from .local import LocalRuntime, SubprocessRuntime
    from .modal import ModalEndpoint, ModalRuntime

_LAZY_EXPORTS = {
    "ComposeProject": "hud.runtime.compose",
    "DockerBindMount": "hud.runtime.compose",
    "DockerEndpoint": "hud.runtime.docker",
    "DockerRuntime": "hud.runtime.docker",
    "HUDRuntime": "hud.runtime.hud",
    "HostedRuntime": "hud.runtime.hosted",
    "LocalRuntime": "hud.runtime.local",
    "ModalEndpoint": "hud.runtime.modal",
    "ModalRuntime": "hud.runtime.modal",
    "Provider": "hud.runtime.core",
    "Runtime": "hud.runtime.core",
    "RuntimeConfig": "hud.runtime.core",
    "RuntimeGPU": "hud.runtime.core",
    "RuntimeLimits": "hud.runtime.core",
    "RuntimeResources": "hud.runtime.core",
    "RuntimeTPU": "hud.runtime.core",
    "Shared": "hud.runtime.core",
    "SubprocessRuntime": "hud.runtime.local",
}

__all__ = [
    "ComposeProject",
    "DockerBindMount",
    "DockerEndpoint",
    "DockerRuntime",
    "HUDRuntime",
    "HostedRuntime",
    "LocalRuntime",
    "ModalEndpoint",
    "ModalRuntime",
    "Provider",
    "Runtime",
    "RuntimeConfig",
    "RuntimeGPU",
    "RuntimeLimits",
    "RuntimeResources",
    "RuntimeTPU",
    "Shared",
    "SubprocessRuntime",
]


def __getattr__(name: str) -> object:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'hud.runtime' has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
