from __future__ import annotations

import contextlib
import importlib.util
import logging
import sys
import sysconfig
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from types import ModuleType

LOGGER = logging.getLogger(__name__)

_SKIP_STEMS = {"conftest", "setup", "__init__", "__main__"}

_source_roots: set[Path] = set()


def _module_name(file: Path) -> tuple[str, Path]:
    parts = [] if file.name == "__init__.py" else [file.stem]
    directory = file.parent
    while (directory / "__init__.py").is_file():
        parts.insert(0, directory.name)
        directory = directory.parent
    if file.parent != directory:
        package_root = directory / parts[0]
        for name, module in sys.modules.copy().items():
            if name != parts[0] and not name.startswith(f"{parts[0]}."):
                continue
            locations = (*getattr(module, "__path__", ()), getattr(module, "__file__", None))
            if any(
                location and not Path(location).resolve().is_relative_to(package_root)
                for location in locations
            ):
                raise ValueError(
                    f"cannot load {file}: package {parts[0]!r} is already imported from "
                    "a different source root; load this source in a separate process"
                )
    else:
        module = sys.modules.get(file.stem)
        if module is not None and getattr(module, "__file__", None) != str(file):
            return f"_hud_mod_{file.stem}_{abs(hash(str(file)))}", directory
    return ".".join(parts), directory


def _check_siblings(file: Path, import_root: Path) -> None:
    own = Path(file.relative_to(import_root).parts[0]).stem
    for entry in import_root.iterdir():
        name = entry.stem if entry.suffix == ".py" else entry.name
        module = sys.modules.get(name)
        if module is None or name == own or not (entry.suffix == ".py" or entry.is_dir()):
            continue
        locations = list(getattr(module, "__path__", ())) or [getattr(module, "__file__", None)]
        roots = {Path(location).resolve().parent for location in locations if location}
        if (roots - {import_root}) & _source_roots:
            raise ValueError(
                f"cannot load {file}: module {name!r} is already imported from "
                "a different source root; load this source in a separate process"
            )


def located_error(exc: Exception, *, source: str | Path, root: Path) -> Exception:
    """The error to raise for ``exc`` from user code: it names the line under ``root`` at fault."""
    stdlib = sysconfig.get_path("stdlib")
    frames = [
        frame
        for frame in traceback.extract_tb(exc.__traceback__)[1:]
        if (path := Path(frame.filename)).is_relative_to(root)
        and {"site-packages", "dist-packages"}.isdisjoint(path.parts)
        and not path.is_relative_to(stdlib)
    ]
    where = f"{frames[-1].filename}, line {frames[-1].lineno}" if frames else source
    error = ImportError if isinstance(exc, ImportError) else RuntimeError
    return error(f"{where}: {type(exc).__name__}: {exc}")


def load_module(path: str | Path) -> ModuleType:
    """Import a Python file as a throwaway module and return it."""
    file = Path(path).resolve()
    if not file.is_file():
        raise FileNotFoundError(f"module not found: {path}")

    mod_name, import_root = _module_name(file)
    _check_siblings(file, import_root)
    _source_roots.add(import_root)
    spec = importlib.util.spec_from_file_location(mod_name, file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import module: {file}")

    parent = str(import_root)
    sys.path.insert(0, parent)
    try:
        package = mod_name.rpartition(".")[0]
        if package:
            importlib.import_module(package)
            imported = sys.modules.get(mod_name)
            if imported is not None:
                return imported
        previous = sys.modules.get(mod_name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
            return module
        finally:
            if previous is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = previous
    except Exception as exc:
        raise located_error(exc, source=file, root=import_root) from exc
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(parent)


class Modules(NamedTuple):
    loaded: list[ModuleType]
    skipped: list[str]


def load_modules(path: str | Path) -> Modules:
    """Import a ``.py`` file, or every ``.py`` in a directory but those whose imports fail."""
    target = Path(path).resolve()
    if target.is_file():
        return Modules([load_module(target)], [])
    if not target.is_dir():
        raise FileNotFoundError(f"module not found: {path}")
    modules = Modules([], [])
    for file in sorted(target.glob("*.py")):
        if file.stem in _SKIP_STEMS:
            continue
        name, _ = _module_name(file)
        module = sys.modules.get(name)
        if module is None or getattr(module, "__file__", None) != str(file):
            try:
                module = load_module(file)
            except ImportError as exc:
                modules.skipped.append(f"{file} failed to import: {exc}")
                LOGGER.warning("%s; skipping it", modules.skipped[-1])
                continue
            sys.modules[name] = module
        modules.loaded.append(module)
    return modules
