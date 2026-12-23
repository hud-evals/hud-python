from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from hud.utils.modules import iter_modules

from .env import Environment, TaskTemplate
from .session import Answer
from .task import HudTask
from .wire import HudProtocolError, error, read_frame, reply, send_frame
from .workspace import Mount, Workspace


def load_environment(
    target: str | Path,
    *,
    name: str | None = None,
    args: dict[str, Any] | None = None,
) -> Environment:
    """Resolve an environment reference to the one ``Environment`` it names."""
    path = Path(target)
    if not path.exists() and path.suffix != ".py" and Path(f"{target}.py").exists():
        path = Path(f"{target}.py")

    package_attribute = (
        (name is not None or bool(args))
        and not isinstance(target, Path)
        and "/" not in str(target)
        and (path / "__init__.py").is_file()
    )
    if path.exists() and not package_attribute:
        if args:
            raise ValueError(f"args= applies to factory targets, not source path {target}")
        modules = list(iter_modules(path))
        matched = {
            id(env): env
            for module in modules
            for attr, env in vars(module).items()
            if isinstance(env, Environment) and (name is None or name in (attr, env.name))
        }
        for module in modules:
            for value in vars(module).values():
                for task in value if isinstance(value, list | tuple) else (value,):
                    if not isinstance(task, HudTask):
                        continue
                    for row in (task, task.verifier):
                        if (
                            row is not None
                            and (env := row.environment) is not None
                            and (name is None or name == env.name)
                        ):
                            matched[id(env)] = env
        if not matched:
            matched = {
                id(template.env): template.env
                for module in modules
                for template in vars(module).values()
                if isinstance(template, TaskTemplate) and name in (None, template.env.name)
            }
        if not matched:
            raise ValueError(f"no Environment{f' named {name!r}' if name else ''} found in {path}")
        if len(matched) > 1:
            raise ValueError(f"multiple Environments in {path}; select one by name")
        return next(iter(matched.values()))

    if path.suffix == ".py" or "/" in str(target):
        raise FileNotFoundError(f"no environment source at {target}")
    obj = getattr(importlib.import_module(str(target)), name or "env")
    env = obj if isinstance(obj, Environment) or not callable(obj) else obj(**args or {})
    if not isinstance(env, Environment):
        raise ValueError(f"{target}:{name or 'env'} resolved to {env!r}, not an Environment")
    return env


__all__ = [
    "Answer",
    "HudProtocolError",
    "Mount",
    "Workspace",
    "error",
    "load_environment",
    "read_frame",
    "reply",
    "send_frame",
]
