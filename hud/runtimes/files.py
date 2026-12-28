from __future__ import annotations

import asyncio
import fnmatch
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Final

from hud.types.runtime import UnsafeFilesError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from hud.types.runtime import Process, Runtime

_CHUNK: Final = 2**20


async def tar_in(runtime: Runtime, source: Path, target: str) -> None:
    """``Runtime.copy_in`` for a runtime whose image has ``tar``."""
    async with runtime.start(("tar", "-xf", "-", "-C", "/")) as process:
        await send_files(process, source, target)


async def tar_out(
    runtime: Runtime, source: str, target: Path, *, service: str, exclude: Sequence[str]
) -> None:
    """``Runtime.copy_out`` for a runtime whose image has ``tar``."""
    path = PurePosixPath(source)
    there = '[ -e "$1/$2" ] || [ -L "$1/$2" ] || exit 66; exec tar -cf - -C "$1" "$2"'
    pack = ("sh", "-c", there, "sh", str(path.parent), path.name)
    async with runtime.start(pack, service=service) as process:
        problem = await receive_files(process, target, exclude)
        if await process.wait() == 66:
            raise FileNotFoundError(f"{source} is not in {service!r} of {runtime.name}")
        if problem:
            raise RuntimeError(f"{runtime.name}: cannot copy {source}: {problem}")


async def send_files(process: Process, source: Path, target: str) -> None:
    """Send ``source``, owned by root and named ``target``, to a command that unpacks at ``/``."""

    def owned_by_root(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    def pack(packed: IO[bytes]) -> None:
        inside = PurePosixPath(target.lstrip("/"))
        with tarfile.open(fileobj=packed, mode="w", format=tarfile.GNU_FORMAT) as archive:
            if source.is_dir():
                for entry in sorted(source.iterdir()):
                    archive.add(entry, str(inside / entry.name), filter=owned_by_root)
            else:
                archive.add(source, str(inside), filter=owned_by_root)
        packed.seek(0)

    errors = asyncio.create_task(process.stderr.read())
    with tempfile.TemporaryFile() as packed:
        await asyncio.to_thread(pack, packed)
        while chunk := await asyncio.to_thread(packed.read, _CHUNK):
            process.stdin.write(chunk)
            await process.stdin.drain()
    process.stdin.write_eof()
    if await process.wait():
        problem = (await errors).decode(errors="replace").strip()
        raise RuntimeError(f"cannot copy to {target}: {problem}")


async def receive_files(process: Process, target: Path, exclude: Sequence[str]) -> str:
    """Unpack what a command writes, one file or folder, to ``target``; return why it failed."""

    def kept(info: tarfile.TarInfo, into: str) -> tarfile.TarInfo | None:
        _, *inner = PurePosixPath(info.name).parts
        ends = range(1, len(inner) + 1)
        within = ["/".join(inner[start:end]) for end in ends for start in range(end)]
        if any(fnmatch.fnmatchcase(name, glob) for name in within for glob in exclude):
            return None
        try:
            return tarfile.data_filter(info, into)
        except tarfile.FilterError:
            if inner:
                return None
            raise

    def unpack(packed: IO[bytes], into: str) -> Path:
        packed.seek(0)
        with tarfile.open(fileobj=packed) as archive:
            archive.extractall(into, filter=kept)  # noqa: S202
        (copied,) = Path(into).iterdir()
        if copied.is_symlink():
            raise UnsafeFilesError(f"{copied.name!r} is a symbolic link")
        return copied

    errors = asyncio.create_task(process.stderr.read())
    with tempfile.TemporaryFile() as packed, tempfile.TemporaryDirectory() as folder:
        while chunk := await process.stdout.read(_CHUNK):
            await asyncio.to_thread(packed.write, chunk)
        if code := await process.wait():
            problem = (await errors).decode(errors="replace").strip()
            said = [line for line in problem.splitlines() if line.startswith("tar: ")]
            changed = [line.endswith("file changed as we read it") for line in said]
            if code != 1 or not changed or not all(changed):
                return problem or f"exit code {code}"
        try:
            copied = await asyncio.to_thread(unpack, packed, folder)
        except tarfile.FilterError as exc:
            raise UnsafeFilesError(str(exc)) from exc
        shutil.move(copied, target)
    return ""


async def require_free_disk(runtime: Runtime, needed_mb: int) -> None:
    """Fail unless ``runtime`` starts with ``needed_mb`` free, for a provider that sets no size."""
    found = await runtime.run(("df", "-Pm", "/"))
    if found.returncode != 0:
        problem = found.stderr.decode(errors="replace")
        raise RuntimeError(f"{runtime.name}: cannot measure its disk: {problem}")
    free = int(found.stdout.split()[-3])
    if free < needed_mb:
        raise RuntimeError(f"{runtime.name}: {needed_mb} MB of disk needed, {free} MB free")
