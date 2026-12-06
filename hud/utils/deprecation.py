"""Deprecation warnings for what hud v0.7.0 removes or changes, and retired import paths."""

from __future__ import annotations

import inspect
import warnings
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar, overload

from hud.utils.exceptions import HudDeprecationWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import FrameType

T = TypeVar("T")


RUNTIME_NAMES = (
    "ComposeProject",
    "DockerBindMount",
    "DockerRuntime",
    "HUDRuntime",
    "HostedRuntime",
    "LocalRuntime",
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
)
"""The runtime names v0.6.23 exported from ``hud.eval.runtime``; ``hud.eval`` and ``hud``
exported subsets of them."""


TRAINING_REPLACEMENT = (
    "train on HUD rollouts with your own trainer, as the `fireworks-rl-training` cookbook does"
)
"""What replaces ``hud.train`` and the ``hud models`` commands built on it."""


def warn_deprecated(
    subject: str, instead: str, *, change: str = "will be removed", stacklevel: int = 2
) -> None:
    """Warn that ``subject`` is deprecated and ``change`` in hud v0.7.0; ``instead`` is the fix.

    ``stacklevel`` counts from the caller, as ``warnings.warn``'s does.
    """
    warnings.warn(
        f"{subject} is deprecated and {change} in hud v0.7.0; {instead}.",
        HudDeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def warn_outside_hud(
    subject: str, instead: str, *, change: str = "will be removed", stacklevel: int = 2
) -> None:
    """``warn_deprecated``, skipped when the using frame is in the ``hud`` package.

    For what the SDK itself still uses in 0.6: hud's own use is not the user's to fix.
    ``stacklevel`` names the using frame, as ``warn_deprecated``'s does. Frames in
    ``dataclasses`` (``dataclasses.replace`` rebuilding an instance) are passed over, so
    the using frame is whoever called into them.
    """
    frame = inspect.currentframe()
    for _ in range(stacklevel):
        frame = frame.f_back if frame is not None else None
    while frame is not None and _module(frame) == "dataclasses":
        frame = frame.f_back
        stacklevel += 1
    module = _module(frame) if frame is not None else ""
    if module == "hud" or module.startswith("hud."):
        return
    warn_deprecated(subject, instead, change=change, stacklevel=stacklevel + 1)


def _module(frame: FrameType) -> str:
    # A module run with ``python -m`` is named ``__main__``; its spec keeps the import name.
    spec = frame.f_globals.get("__spec__")
    return spec.name if spec is not None else frame.f_globals.get("__name__", "")


class DeprecatedAttribute(Generic[T]):
    """An instance attribute whose reads and writes from outside ``hud`` warn.

    The value lives in ``_<name>`` on the instance, which the owner's own code uses.
    """

    def __init__(self, instead: str) -> None:
        self._instead = instead
        self._subject = ""
        self._storage = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self._subject = f"`{owner.__name__}.{name}`"
        self._storage = f"_{name}"

    @overload
    def __get__(self, instance: None, owner: type) -> DeprecatedAttribute[T]: ...
    @overload
    def __get__(self, instance: object, owner: type) -> T: ...
    def __get__(self, instance: object | None, owner: type) -> DeprecatedAttribute[T] | T:
        if instance is None:
            return self
        warn_outside_hud(self._subject, self._instead)
        return getattr(instance, self._storage)

    def __set__(self, instance: object, value: T) -> None:
        warn_outside_hud(self._subject, self._instead)
        setattr(instance, self._storage, value)


class Retired(NamedTuple):
    """How to load a retired name's value, and what the warning tells the caller instead."""

    load: Callable[[], Any]
    instead: str


def _import(module: str, name: str) -> Any:
    return getattr(import_module(module), name)


def served_from(module: str, *names: str, instead: str) -> dict[str, Retired]:
    """Entries for names whose value loads from ``module``, with ``instead`` in the warning."""
    return {name: Retired(partial(_import, module, name), instead) for name in names}


def moved_to(module: str, *names: str) -> dict[str, Retired]:
    """Entries for names that now import from ``module`` under the same name."""
    return served_from(module, *names, instead=f"import it from `{module}`")


def resolve_retired(
    module: str, name: str, retired: Mapping[str, Retired], *, outside_hud: bool = False
) -> Any:
    """Return a retired name's value for a module ``__getattr__``, with a warning.

    The warning is attributed to the caller's import or attribute access; with
    ``outside_hud`` it is skipped when that caller is in the ``hud`` package. Names
    not in ``retired`` raise ``AttributeError``, so imports of names that never
    existed fail as before.
    """
    entry = retired.get(name)
    if entry is None:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    warn = warn_outside_hud if outside_hud else warn_deprecated
    warn(f"`{name}` from `{module}`", entry.instead, stacklevel=3)
    return entry.load()
