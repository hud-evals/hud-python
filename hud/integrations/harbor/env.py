from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import shlex
import shutil
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hud.capabilities import MCP
from hud.environment.env import Environment
from hud.environment.workspace import Mount
from hud.integrations.harbor.config import ControllerConfig, TaskSpec
from hud.integrations.harbor.rewardkit import read_subscores
from hud.types.grade import Grade
from hud.utils.process import (
    ProcessResult,
    create_process_group_exec,
    export_environment,
    resolve_env_templates,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from hud.environment.namespace import NamespaceProcess

CONTROLLER_ROOT = Path("/controller")
TESTS = Path("/tests")
LOGS = Path("/logs")
VERIFIER_LOGS = LOGS / "verifier"
AGENT_ANSWER = LOGS / "agent_answer.txt"
ARTIFACTS = LOGS / "artifacts"
DOCKER = CONTROLLER_ROOT / "bin" / "docker"
CONFIG = ControllerConfig.model_validate_json((CONTROLLER_ROOT / "config.json").read_text("utf-8"))
TASK_ROOT = Path("/rootfs")
RUNTIME_ROOT = Path("/runtime")
DOCKER_SOCKET = Path("/var/run/docker.sock")
MANAGED_AGENTS = Path("/usr/local/lib/agents")

for policy in (CONFIG.environment, CONFIG.agent):
    policy.env = resolve_env_templates(policy.env)
export_environment(CONFIG.environment.env)
TASK_ENV = {**CONFIG.image_env, **CONFIG.environment.env}
WORKDIR = Path(CONFIG.workdir)
if not WORKDIR.is_absolute():
    raise ValueError(f"Harbor workdir must be absolute: {WORKDIR}")
TASK_WORKDIR = TASK_ROOT / WORKDIR.relative_to("/")
GPU_DRIVER_MOUNTS = tuple(
    Mount("ro", src=str(path), dst=str(path))
    for path in sorted(
        (
            {
                path
                for root in (Path("/usr/lib"), Path("/usr/lib64"))
                if root.is_dir()
                for path in root.rglob("*.so*")
                if path.name.startswith(("libcuda.so", "libnvidia-"))
                and (path.is_file() or path.is_symlink())
            }
            | {
                path
                for path in Path("/usr/bin").glob("nvidia-*")
                if path.is_file() or path.is_symlink()
            }
        )
        if Path("/dev/nvidiactl").exists()
        else set()
    )
)


@dataclass(frozen=True, slots=True)
class Account:
    identity: tuple[int, int] | None
    default_env: dict[str, str]


def records(path: Path, width: int) -> list[list[str]]:
    lines = path.read_text("utf-8").splitlines() if path.is_file() else []
    return [fields for line in lines if len(fields := line.split(":")) >= width]


def account(user: str | int | None, root: Path) -> Account:
    spec = str(user or "")
    if not spec:
        return Account(None, {})
    user_name, separator, group_name = spec.partition(":")
    passwd = records(root / "etc/passwd", 6)
    if user_name.isdigit():
        uid = int(user_name)
        entry = next((fields for fields in passwd if int(fields[2]) == uid), None)
    else:
        entry = next((fields for fields in passwd if fields[0] == user_name), None)
        if entry is None:
            raise ValueError(f"Harbor user {spec!r} does not exist in this image")
        uid = int(entry[2])
    if not separator:
        gid = int(entry[3]) if entry is not None else 0
    elif group_name.isdigit():
        gid = int(group_name)
    else:
        groups = records(root / "etc/group", 3)
        group = next((int(fields[2]) for fields in groups if fields[0] == group_name), None)
        if group is None:
            raise ValueError(f"Harbor group {group_name!r} does not exist in this image")
        gid = group
    if (uid, gid) == (0, 0):
        return Account(None, {})
    return Account((uid, gid), {"HOME": entry[5]} if entry is not None and entry[5] else {})


agent = CONFIG.agent
image_identity = account(CONFIG.image_user, TASK_ROOT).identity
agent_account = account(agent.user, TASK_ROOT)
agent_hosts = frozenset(agent.network.allowed_hosts)
environment_hosts = frozenset(CONFIG.environment.network.allowed_hosts)
rooted_at_filesystem = len(WORKDIR.parts) == 1
ARTIFACTS.mkdir(parents=True, exist_ok=True)
ARTIFACTS.chmod(0o777)
task_mounts = (*CONFIG.mounts, Mount("rw", src=str(ARTIFACTS), dst=str(ARTIFACTS)))
agent_mounts = (
    *task_mounts,
    Mount("tmpfs", dst=str(TESTS)),
    Mount("tmpfs", dst=str(VERIFIER_LOGS)),
    Mount("ro", src="/dev/null", dst=str(AGENT_ANSWER)),
)
verifier_mounts = (
    *task_mounts,
    Mount("rw", src=str(TESTS), dst=str(TESTS)),
    Mount("rw", src=str(LOGS), dst=str(LOGS)),
)

env = Environment(CONFIG.name)
for capability in CONFIG.capabilities:
    env.add_capability(MCP(**capability))
workspace = env.workspace(
    TASK_WORKDIR,
    guest_path=WORKDIR.as_posix(),
    system_mounts=(
        Mount("rw", src=str(TASK_ROOT), dst="/"),
        Mount("dev", dst="/dev"),
        Mount("proc", dst="/proc"),
        *GPU_DRIVER_MOUNTS,
        Mount("ro", src=str(MANAGED_AGENTS), dst=str(MANAGED_AGENTS), optional=True),
    ),
    mounts=agent_mounts,
    credentials_dir=RUNTIME_ROOT / "session-keys",
    hosts_path=RUNTIME_ROOT / "hosts",
    shell_uid=agent_account.identity[0] if agent_account.identity else None,
    shell_gid=agent_account.identity[1] if agent_account.identity else None,
    hand_over_root=False,
    track_files=not rooted_at_filesystem,
    env={**agent_account.default_env, **TASK_ENV, **agent.env},
    network=agent.network.enabled,
    allowed_hosts=agent_hosts,
    peers=CONFIG.peers,
    local_aliases=CONFIG.local_aliases,
    ports=CONFIG.ports,
    require_isolation=True,
)


async def start_entrypoint() -> NamespaceProcess | None:
    entrypoint = CONFIG.entrypoint
    if not entrypoint:
        return None
    sandbox = await workspace.sandbox_pid()
    if sandbox is None:
        raise RuntimeError("Harbor entrypoints require an isolated workspace")
    process = await workspace.launch(
        [*entrypoint, "sh", "-c", "sleep infinity"],
        env=TASK_ENV,
        identity=image_identity,
        inherit_workspace_env=False,
        no_new_privs=False,
        persistent=True,
    )
    await asyncio.sleep(0)
    if process.returncode is not None:
        raise RuntimeError(f"Harbor environment entrypoint exited with status {process.returncode}")
    return process


async def wait_until_healthy(entrypoint: NamespaceProcess | None) -> None:
    healthcheck = CONFIG.environment.healthcheck
    if healthcheck is None:
        return
    loop = asyncio.get_running_loop()
    start_period = healthcheck.start_period_sec
    start_period_end = loop.time() + start_period
    delay = healthcheck.start_interval_sec if start_period > 0 else healthcheck.interval_sec
    failures = 0
    while True:
        await asyncio.sleep(delay)
        in_start_period = loop.time() < start_period_end
        if entrypoint is not None and entrypoint.returncode is not None:
            raise RuntimeError(
                f"Harbor environment entrypoint exited with status {entrypoint.returncode}"
            )
        result = await workspace.run(
            ["sh", "-c", healthcheck.command],
            env=TASK_ENV,
            identity=image_identity,
            inherit_workspace_env=False,
            allowed_hosts=None if environment_hosts == agent_hosts else environment_hosts,
            no_new_privs=False,
            max_wait=healthcheck.timeout_sec,
        )
        if result.returncode == 0 and not result.timed_out:
            return

        if in_start_period:
            delay = healthcheck.start_interval_sec
        else:
            failures += 1
            if failures >= healthcheck.retries:
                detail = result.stderr.decode("utf-8", "replace").strip()
                raise RuntimeError(
                    f"Harbor environment healthcheck failed after {failures} attempts"
                    + (f": {detail}" if detail else "")
                )
            delay = healthcheck.interval_sec


async def docker(*args: str, max_wait: float = 60.0, check: bool = True) -> ProcessResult:
    process = await create_process_group_exec(
        str(DOCKER),
        "--host",
        f"unix://{DOCKER_SOCKET}",
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    result = await process.complete(max_wait=max_wait)
    if result.timed_out:
        raise TimeoutError(f"docker {' '.join(args)} timed out after {max_wait:g}s")
    if check and result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"docker {' '.join(args)} failed: {detail}")
    return result


async def compose_containers() -> dict[str, str]:
    if not await asyncio.to_thread(DOCKER_SOCKET.exists):
        raise RuntimeError("Compose service access is unavailable in this runtime")
    project = await docker(
        "inspect",
        "--format",
        '{{ index .Config.Labels "com.docker.compose.project" }}',
        socket.gethostname(),
    )
    project_name = project.stdout.decode().strip()
    if not project_name:
        raise RuntimeError("the Harbor container has no Compose project label")
    listed = await docker(
        "ps",
        "--filter",
        f"label=com.docker.compose.project={project_name}",
        "--format",
        '{{.ID}} {{.Label "com.docker.compose.service"}}',
    )
    return {
        service: container_id
        for line in listed.stdout.decode().splitlines()
        for container_id, service in (line.split(maxsplit=1),)
    }


def compose_services() -> Callable[[str], Awaitable[str]]:
    """Return a lookup from a Compose service to its container id; ``main`` is ``""``."""
    services: dict[str, str] = {}

    async def container(service: str) -> str:
        if service == "main":
            return ""
        if service in services:
            return services[service]
        if not services:
            services.update(await compose_containers())
        try:
            return services[service]
        except KeyError as error:
            raise RuntimeError(f"Compose service {service!r} is not running") from error

    return container


async def run_collect_hooks(task: TaskSpec, container: Callable[[str], Awaitable[str]]) -> None:
    for hook in task.collect:
        service = hook.service
        container_id = await container(service)
        if container_id:
            await docker(
                "exec",
                container_id,
                "sh",
                "-c",
                hook.command,
                max_wait=hook.timeout_sec,
            )
        else:
            execution = await workspace.run(
                ["sh", "-c", hook.command],
                mounts=task_mounts,
                env=TASK_ENV,
                identity=image_identity,
                inherit_workspace_env=False,
                allowed_hosts=None,
                no_new_privs=False,
                max_wait=hook.timeout_sec,
            )
            if execution.timed_out:
                raise TimeoutError(
                    f"collect hook on {service!r} timed out after {hook.timeout_sec:g}s"
                )
            if execution.returncode != 0:
                detail = execution.stderr.decode("utf-8", "replace").strip()
                raise RuntimeError(f"collect hook on {service!r} failed: {detail}")


@env.template(id="run", description="Run a Harbor task")
async def run(instruction: str, task: TaskSpec) -> AsyncGenerator[Any, Any]:
    clear_grading_files()
    AGENT_ANSWER.parent.mkdir(parents=True, exist_ok=True)
    AGENT_ANSWER.touch()
    clear(ARTIFACTS)
    entrypoint = None
    try:
        entrypoint = await start_entrypoint()
        await wait_until_healthy(entrypoint)
        answer = yield instruction
        if entrypoint is not None and entrypoint.returncode is not None:
            raise RuntimeError(
                f"Harbor environment entrypoint exited with status {entrypoint.returncode}"
            )
        await run_collect_hooks(task, compose_services())
        yield await grade(task.id, task.verifier_timeout, answer)
    finally:
        clear_grading_files()
        await workspace.discard_sandbox()
        if entrypoint is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(entrypoint.wait(), 10.0)


def clear(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    if not path.is_dir():
        path.mkdir(parents=True)
        return
    for child in path.iterdir():
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)


def clear_grading_files() -> None:
    for path in (TESTS, VERIFIER_LOGS):
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(path)
    with contextlib.suppress(FileNotFoundError):
        if AGENT_ANSWER.is_dir() and not AGENT_ANSWER.is_symlink():
            shutil.rmtree(AGENT_ANSWER)
        else:
            AGENT_ANSWER.unlink()


def verifier_command(script: Path) -> list[str]:
    for line in script.read_text("utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#!"):
            return [*shlex.split(stripped[2:]), str(script)]
        if stripped and not stripped.startswith("#"):
            break
    return ["/bin/sh", str(script)]


async def grade(task_id: str, timeout_sec: float, answer: Any) -> Grade:
    clear(TESTS)
    shutil.copytree(CONTROLLER_ROOT / "tests" / task_id, TESTS, symlinks=True, dirs_exist_ok=True)
    test_script = TESTS / "test.sh"
    test_script.chmod(test_script.stat().st_mode | 0o111)

    clear(VERIFIER_LOGS)
    AGENT_ANSWER.write_text("" if answer is None else str(answer), encoding="utf-8")

    verifier = CONFIG.verifier
    verifier_account = account(verifier.user, TASK_ROOT)
    if verifier_account.identity:
        for root in (TESTS, VERIFIER_LOGS, ARTIFACTS):
            for path in (root, *root.rglob("*")):
                os.lchown(path, *verifier_account.identity)

    execution = await workspace.run(
        verifier_command(test_script),
        mounts=verifier_mounts,
        env={**verifier_account.default_env, **TASK_ENV, **resolve_env_templates(verifier.env)},
        identity=verifier_account.identity,
        inherit_workspace_env=False,
        allowed_hosts=verifier.network.allowed_hosts,
        no_new_privs=False,
        max_wait=timeout_sec,
        writable_hosts=True,
    )
    return evaluation(execution, timeout_sec)


def evaluation(execution: ProcessResult, timeout_sec: float) -> Grade:
    info: dict[str, Any] = {
        "exit_code": execution.returncode,
        "stdout": execution.stdout.decode("utf-8", "replace"),
        "stderr": execution.stderr.decode("utf-8", "replace"),
    }
    if execution.timed_out:
        info["verifier_timeout_sec"] = timeout_sec
        return Grade(
            reward=0.0,
            content=f"Harbor verifier timed out after {timeout_sec:.0f}s",
            info=info,
        )

    score, reward_info = reward()
    info.update(reward_info)
    if score is None:
        return Grade(
            reward=0.0,
            content="Harbor verifier did not write a numeric reward",
            info=info,
        )
    try:
        subscores = read_subscores(VERIFIER_LOGS / "reward-details.json", score)
    except ValueError as error:
        info["reward_details_error"] = str(error)
        subscores = None
    return Grade(reward=score, info=info, subscores=subscores)


def reward() -> tuple[float | None, dict[str, Any]]:
    reward_json = VERIFIER_LOGS / "reward.json"
    if reward_json.is_file():
        try:
            data = json.loads(reward_json.read_text("utf-8"))
        except json.JSONDecodeError:
            return None, {"reward_parse_error": "reward.json is not valid JSON"}
        candidates = [data]
        if isinstance(data, dict):
            candidates.extend((data.get("reward"), data.get("score")))
        for value in candidates:
            if isinstance(value, int | float) and not isinstance(value, bool):
                score = float(value)
                if math.isfinite(score):
                    return score, {"reward_file": str(reward_json)}
        if isinstance(data, dict) and data and not data.keys() & {"reward", "score"}:
            raise ValueError(
                f"reward.json has no 'reward', only {sorted(data)}; add a 'reward' that "
                "combines them"
            )
        return None, {"reward_parse_error": "reward.json has no numeric reward"}

    reward_text = VERIFIER_LOGS / "reward.txt"
    if reward_text.is_file():
        text = reward_text.read_text("utf-8").strip()
        try:
            score = float(text)
        except ValueError:
            score = math.nan
        if math.isfinite(score):
            return score, {"reward_file": str(reward_text)}
        return None, {"reward_parse_error": text}
    return None, {}
