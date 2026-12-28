from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import secrets
import shlex
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Self

import yaml
from pydantic import (
    AnyUrl,
    BaseModel,
    BeforeValidator,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from hud.capabilities import MCP, Command
from hud.capabilities.ssh import File
from hud.integrations.harbor.rewardkit import read_subscores
from hud.runtimes.shell import open_shell
from hud.runtimes.ssh import serve_ssh
from hud.types.grade import Grade
from hud.types.runtime import (
    ComposeProject,
    Provider,
    Runtime,
    RuntimeConfig,
    RuntimeGPU,
    RuntimeLimits,
    RuntimeResources,
    SavedPath,
)
from hud.types.task import Setup, Solution, Task
from hud.types.trace import Observation, Trace
from hud.utils.process import resolve_env_templates

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

_ENVIRONMENT: Final = "environment"

User = str | int
Unsupported = Annotated[None, Field(description="Harbor acts on it and this does not yet")]


class Network(BaseModel):
    network_mode: Literal["public", "no-network", "allowlist"] | None = None
    allowed_hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _hosts_need_an_allowlist(self) -> Self:
        if self.allowed_hosts and self.network_mode != "allowlist":
            raise ValueError("allowed_hosts needs network_mode = 'allowlist'")
        return self

    @property
    def hosts(self) -> list[str] | None:
        return None if self.network_mode in (None, "public") else self.allowed_hosts


class Healthcheck(BaseModel):
    command: str
    interval_sec: float = 5.0
    timeout_sec: float = 30.0
    start_period_sec: float = 0.0
    start_interval_sec: float = 5.0
    retries: int = 3


class McpServer(BaseModel):
    name: str
    transport: Literal["sse", "streamable-http", "http"] = "sse"
    url: AnyUrl
    headers: Unsupported = None


class Environment(Network):
    build_timeout_sec: float = 600.0
    docker_image: str | None = None
    os: Literal["linux"] = "linux"
    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int = 0
    gpu_types: list[str] | None = None
    env: dict[str, str] = Field(default_factory=dict)
    healthcheck: Healthcheck | None = None
    workdir: str | None = None
    mcp_servers: list[McpServer] = Field(default_factory=list)
    skills_dir: Unsupported = None
    tpu: Unsupported = None
    memory: Unsupported = None
    storage: Unsupported = None

    @model_validator(mode="before")
    @classmethod
    def _older_name(cls, table: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if "allow_internet" in table and "network_mode" not in table:
            mode = "public" if table["allow_internet"] else "no-network"
            return {**table, "network_mode": mode}
        return table


class AgentTable(Network):
    timeout_sec: float | None = None
    user: User | None = None


class Collect(BaseModel):
    command: str
    service: str = "main"
    timeout_sec: float = 60.0
    user: User | None = None


class VerifierTable(Network):
    timeout_sec: float | None = None
    env: dict[str, str] = Field(default_factory=dict)
    user: User | None = None
    environment_mode: Literal["shared", "separate"] | None = None
    environment: Environment | None = None
    collect: list[Collect] = Field(default_factory=list)

    @property
    def mode(self) -> Literal["shared", "separate"] | None:
        return self.environment_mode or ("separate" if self.environment else None)


class ArtifactTable(BaseModel):
    source: str
    service: str = "main"
    exclude: list[str] = Field(default_factory=list)

    @field_validator("source")
    @classmethod
    def _is_below_the_root(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path == PurePosixPath("/") or ".." in path.parts:
            raise ValueError(f"artifact {value!r} must name a path below /, without '..'")
        return str(PurePosixPath("/", path))


Artifacts = list[
    Annotated[
        ArtifactTable,
        BeforeValidator(lambda value: {"source": value} if isinstance(value, str) else value),
    ]
]


class StepTable(BaseModel):
    name: str
    agent: AgentTable = AgentTable()
    verifier: VerifierTable = VerifierTable()
    min_reward: float | None = None
    healthcheck: Healthcheck | None = None
    artifacts: Artifacts = Field(default_factory=list)

    @field_validator("min_reward", mode="before")
    @classmethod
    def _of_the_reward(cls, least: JsonValue) -> JsonValue:
        if isinstance(least, dict):
            if least.keys() != {"reward"}:
                raise ValueError(f"set on {sorted(least)}; only 'reward' is supported")
            return least["reward"]
        return least


class SolutionTable(BaseModel):
    env: dict[str, str] = Field(default_factory=dict)


class TaskToml(BaseModel):
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    environment: Environment = Environment()
    agent: AgentTable = AgentTable()
    verifier: VerifierTable = VerifierTable()
    solution: SolutionTable = SolutionTable()
    artifacts: Artifacts = Field(default_factory=list)
    steps: list[StepTable] = Field(default_factory=list)
    multi_step_reward_strategy: Literal["mean", "final"] = "mean"


class Tests(BaseModel, extra="forbid", frozen=True):
    folders: list[SavedPath] = Field(description="Copied to /tests; none when the image has them")
    env: dict[str, str]
    user: User | None
    timeout: float
    network: str = Field(description="One of the runtime's ``networks``")
    workdir: str | None

    async def grade(self, runtime: Runtime, trace: Trace) -> Grade:
        env = resolve_env_templates(self.env)
        clean = "rm -rf /logs/verifier/*" + (" /tests" if self.folders else "")
        await _checked(runtime, clean, user="root")
        for folder in self.folders:
            await runtime.copy_in(folder, "/tests")
        report = "/logs/verifier/test-stdout.txt"
        with tempfile.TemporaryDirectory(prefix="hud-harbor-") as folder:
            answer, logs = Path(folder, "agent_answer.txt"), Path(folder, "verifier")
            await asyncio.to_thread(answer.write_text, trace.content or "")
            await runtime.copy_in(answer, f"/logs/{answer.name}")
            await _checked(runtime, "chmod +x /tests/test.sh", user="root")
            try:
                await runtime.use_network(self.network)
                done = await runtime.run(
                    ("sh", "-c", f"/tests/test.sh > {report} 2>&1"),
                    user=self.user,
                    cwd=self.workdir,
                    env=env,
                    timeout=self.timeout,
                )
                await runtime.copy_out("/logs/verifier", logs)
            finally:
                await _checked(runtime, clean, user="root")
                await runtime.use_network(_ENVIRONMENT)
            late = f"timed out after {self.timeout:g}s" if done.timed_out else None
            return _verdict(logs, late)


class HarborTask(Task):
    """A Harbor task, one of its steps, or the tests of either in a runtime of their own."""

    solution: Solution[Command] | None = None
    prompt: str = ""
    user: User | None = None
    network: str = Field(default=_ENVIRONMENT, description="One of the runtime's ``networks``")
    workdir: str | None = None
    healthcheck: Healthcheck | None = None
    files: SavedPath | None = Field(default=None, description="Copied to the workdir")
    ready: Healthcheck | None = Field(default=None, description="Passes once files are set up")
    collect: list[Collect] = Field(default=[])
    mcp_servers: list[McpServer] = Field(default=[])
    artifacts: list[ArtifactTable] = Field(default=[], description="Taken from the graded runtime")
    tests: Tests | None = None

    def session(self, place: Provider, run_id: str, /) -> AbstractAsyncContextManager[Runtime]:
        """The task's runtime, once healthy; its ``env`` reads ``${NAME}`` from this machine."""
        networks = {_ENVIRONMENT}
        for each in (self, *self.then):
            networks.add(each.network)
            if each.tests:
                networks.add(each.tests.network)
                resolve_env_templates(each.tests.env)
        config = self.runtime_config or RuntimeConfig()
        if missing := networks - config.networks.keys():
            raise ValueError(
                f"runtime_config of {self.slug!r} lacks the networks {sorted(missing)}; change a "
                "loaded row with runtime_config.with_overrides(...), which keeps them"
            )
        changes: dict[str, Any] = {"env": resolve_env_templates(config.env)}
        if config.compose:
            built = {"MAIN_IMAGE_NAME": f"harbor-{secrets.token_hex(6)}"}
            variables = {**(config.compose.variables or {}), **built}
            changes["compose"] = config.compose.model_copy(update={"variables": variables})
        config = config.model_copy(update=changes)
        return self._ready(place(self.model_copy(update={"runtime_config": config})))

    @property
    def grading_timeout(self) -> float:
        tests = self.verifier.tests if self.verifier else self.tests
        return (tests.timeout if tests else 0) + sum(hook.timeout_sec for hook in self.collect)

    @contextlib.asynccontextmanager
    async def _ready(
        self, placing: AbstractAsyncContextManager[Runtime]
    ) -> AsyncGenerator[Runtime]:
        async with placing as runtime:
            await runtime.use_network(_ENVIRONMENT)
            folders = "mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 777 /logs/*"
            await _checked(runtime, folders, user="root")
            if self.healthcheck is not None:
                await _healthy(runtime, self.healthcheck, self.workdir)
            yield runtime

    async def receive(self, session: Runtime, graded: Runtime, /) -> None:
        for artifact in self.artifacts:
            await _hand_over(artifact, graded, session)

    @contextlib.asynccontextmanager
    async def setup(
        self, session: Runtime, /, *, observe: Callable[[Observation], None] | None = None
    ) -> AsyncGenerator[Setup]:
        await _checked(session, "true", user=self.user, cwd=self.workdir)
        await _checked(session, "rm -rf /logs/agent/*", user="root")
        if self.files is not None:
            where = (await session.run(("pwd",), cwd=self.workdir)).stdout.decode().strip()
            await session.copy_in(self.files, where)
            if await asyncio.to_thread((self.files / "setup.sh").is_file):
                await _checked(session, "bash setup.sh", user=self.user, cwd=self.workdir)
        if self.ready is not None:
            await _healthy(session, self.ready, self.workdir, self.user)
        servers = [
            MCP(
                name=server.name,
                url=server.url,
                transport="sse" if server.transport == "sse" else "streamable-http",
            )
            for server in self.mcp_servers
        ]
        try:
            await session.use_network(self.network)
            async with (
                open_shell(session, user=self.user, cwd=self.workdir) as shell,
                serve_ssh(shell, cwd=self.workdir) as ssh,
            ):
                yield Setup(self.prompt, shell=shell, capabilities=[ssh, *servers])
        finally:
            await session.use_network(_ENVIRONMENT)
        for hook in sorted(self.collect, key=lambda hook: hook.service != "main"):
            started_at = datetime.now(UTC)
            done = await session.run(
                ("sh", "-c", hook.command),
                service=hook.service,
                user=hook.user,
                timeout=hook.timeout_sec,
            )
            if done.returncode != 0 and observe is not None:
                why = f"timed out after {hook.timeout_sec:g}s" if done.timed_out else "failed"
                said = done.stderr.decode(errors="replace")
                observe(
                    Observation(
                        name="harbor.collect",
                        schema="hud.harbor.collect.v1",
                        payload=hook.model_dump(mode="json"),
                        started_at=started_at,
                        ended_at=datetime.now(UTC),
                        error=f"collect hook in {hook.service!r} {why}: {said}",
                    )
                )

    async def grade(self, session: Runtime, rollouts: Sequence[Trace], /) -> list[Grade | None]:
        if self.tests is None:
            return [None for _ in rollouts]
        return [await self.tests.grade(session, trace) for trace in rollouts]


async def _hand_over(artifact: ArtifactTable, source: Runtime, target: Runtime) -> None:
    with tempfile.TemporaryDirectory(prefix="hud-harbor-") as folder:
        copy = Path(folder, "copy")
        try:
            await source.copy_out(
                artifact.source, copy, service=artifact.service, exclude=artifact.exclude
            )
        except FileNotFoundError:
            return
        is_folder = await asyncio.to_thread(copy.is_dir)
        path = PurePosixPath(artifact.source)
        where = shlex.quote(str(path if is_folder else path.parent))
        make = f"mkdir -p {where} && chmod 777 {where}"
        if is_folder:
            make += f" && find {where} -mindepth 1 -delete"
        await _checked(target, make, user="root")
        await target.copy_in(copy, artifact.source)


async def _checked(
    runtime: Runtime, script: str, *, user: User | None, cwd: str | None = None
) -> None:
    done = await runtime.run(("sh", "-c", script), user=user, cwd=cwd)
    if done.returncode:
        raise RuntimeError(f"{script!r} failed: {done.stderr.decode(errors='replace')}")


async def _healthy(
    runtime: Runtime, check: Healthcheck, cwd: str | None, user: User | None = None
) -> None:
    began = asyncio.get_running_loop().time()
    failures = 0
    while True:
        starting = asyncio.get_running_loop().time() - began < check.start_period_sec
        command = ("sh", "-c", check.command)
        done = await runtime.run(command, user=user, cwd=cwd, timeout=check.timeout_sec)
        if done.returncode == 0:
            return
        failures += not starting
        if not starting and failures >= check.retries:
            why = "timed out" if done.timed_out else done.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"healthcheck failed {failures} times: {why}")
        await asyncio.sleep(check.start_interval_sec if starting else check.interval_sec)


def _verdict(logs: Path, timed_out: str | None) -> Grade:
    report = logs / "test-stdout.txt"
    output = report.read_text(errors="replace")[-20_000:] if report.is_file() else ""
    try:
        if timed_out is not None:
            raise ValueError(timed_out)
        if (logs / "reward.json").is_file():
            wrote = json.loads((logs / "reward.json").read_text())
        elif (logs / "reward.txt").is_file():
            wrote = float((logs / "reward.txt").read_text())
        else:
            raise ValueError("wrote no reward")
        named = wrote if isinstance(wrote, dict) else {"reward": wrote}
        if "reward" not in named and len(named) != 1:
            raise RuntimeError(f"reward.json has no 'reward', only {sorted(named)}")
        reward = named["reward"] if "reward" in named else next(iter(named.values()))
        grade = Grade(reward=reward, content=output, info={"rewards": named})
    except ValueError as exc:
        return Grade(reward=0.0, content=f"the tests gave no verdict: {exc}\n{output}")
    try:
        grade.subscores = read_subscores(logs / "reward-details.json", grade.reward)
    except ValueError as exc:
        grade.info["reward_details_error"] = str(exc)
    return grade


def load(folder: Path, images: Mapping[Path, str]) -> HarborTask:
    """The task at ``folder``; ``images`` names the image built from each folder's Dockerfile."""
    toml = folder / "task.toml"
    table = TaskToml.model_validate(tomllib.loads(toml.read_text()) if toml.is_file() else {})
    environment = table.environment
    networks = {_ENVIRONMENT: environment.hosts}
    tasks: list[HarborTask] = []
    for step in table.steps or [StepTable(name=folder.name)]:
        home = folder / "steps" / step.name if table.steps else folder
        task, limits = _task(folder, home, table, step, images)
        tasks.append(task)
        networks |= limits
    first, *later = tasks
    where = folder / "environment"
    image = environment.docker_image or images.get(where)
    return first.model_copy(
        update={
            "slug": folder.name,
            "runtime_config": _config(environment, where, image, networks),
            "then": tuple(later),
            "reward": "last" if table.multi_step_reward_strategy == "final" else None,
        }
    )


def _task(
    folder: Path, home: Path, table: TaskToml, step: StepTable, images: Mapping[Path, str]
) -> tuple[HarborTask, dict[str, list[str] | None]]:
    environment, agent, checks = table.environment, step.agent, step.verifier
    if (home / "trajectory.json").is_file():
        raise ValueError(f"{home.name} starts from an earlier conversation, which is not supported")
    artifacts = _to_hand_over([*table.artifacts, *step.artifacts])
    verifier = _verifier(folder, home, table, checks, images, artifacts)
    limit = _limit(f"{home.name} agent", agent, table.agent)
    checked = _limit(f"{home.name} tests", checks, table.verifier)
    tests = None
    if verifier is None:
        folders, network = (folder / "tests", home / "tests"), next(iter(checked), _ENVIRONMENT)
        tests = _tests(folders, checks, table.verifier, environment, network)
    task = HarborTask(
        slug=step.name,
        healthcheck=environment.healthcheck,
        metadata=table.metadata,
        timeout=agent.timeout_sec or table.agent.timeout_sec,
        solution=_solution((home / "solution", folder / "solution"), table.solution.env),
        verifier=verifier,
        min_reward=step.min_reward,
        prompt=(home / "instruction.md").read_text(),
        user=table.agent.user if agent.user is None else agent.user,
        network=next(iter(limit), _ENVIRONMENT),
        workdir=environment.workdir,
        files=home / "workdir" if home != folder and (home / "workdir").is_dir() else None,
        ready=step.healthcheck,
        collect=[*table.verifier.collect, *checks.collect],
        mcp_servers=environment.mcp_servers,
        tests=tests,
    )
    return task, limit | checked


def _verifier(
    folder: Path,
    home: Path,
    table: TaskToml,
    own: VerifierTable,
    images: Mapping[Path, str],
    artifacts: list[ArtifactTable],
) -> HarborTask | None:
    shared, environment = table.verifier, table.environment
    if (own.mode or shared.mode) != "separate":
        return None
    settings = own.environment or shared.environment or environment
    folders = (folder / "tests", home / "tests")
    where, image = folder / "environment", environment.docker_image
    for layer, tests in ((own, home / "tests"), (shared, folder / "tests")):
        named = layer.environment.docker_image if layer.environment else None
        if named or any((tests / f).is_file() for f in ("Dockerfile", "docker-compose.yaml")):
            folders, where, image = (), tests, named
            break
    limit = _limit(f"{home.name} tests", own, shared)
    networks = {_ENVIRONMENT: settings.hosts, **limit}
    return HarborTask(
        slug=home.name,
        artifacts=artifacts,
        workdir=settings.workdir,
        runtime_config=_config(settings, where, image or images.get(where), networks),
        healthcheck=settings.healthcheck,
        tests=_tests(folders, own, shared, settings, next(iter(limit), _ENVIRONMENT)),
    )


def _tests(
    folders: Sequence[Path],
    own: VerifierTable,
    shared: VerifierTable,
    settings: Environment,
    network: str,
) -> Tests:
    if folders and not any((folder / "test.sh").is_file() for folder in folders):
        raise ValueError(f"no test.sh in {' or '.join(map(str, dict.fromkeys(folders)))}")
    return Tests(
        folders=[folder for folder in dict.fromkeys(folders) if folder.is_dir()],
        env={**shared.env, **own.env},
        user=shared.user if own.user is None else own.user,
        timeout=own.timeout_sec or shared.timeout_sec or 600.0,
        network=network,
        workdir=settings.workdir,
    )


def _config(
    settings: Environment,
    where: Path,
    image: str | None,
    networks: dict[str, list[str] | None],
) -> RuntimeConfig:
    compose = where / "docker-compose.yaml"
    main: dict[str, Any] = {}
    project = None
    variables = {
        "CONTEXT_DIR": ".",
        "PREBUILT_IMAGE_NAME": image,
        "CPUS": f"{settings.cpus:g}" if settings.cpus else None,
        "MEMORY": f"{settings.memory_mb}M" if settings.memory_mb else None,
    }
    if compose.is_file():
        main = yaml.safe_load(compose.read_text())["services"].get("main") or {}
    if {"image", "build"} & main.keys():
        image = None
    elif image is None:
        name = re.sub("[^a-z0-9]+", "-", f"harbor-{where.parent.name}-{where.name}".lower())
        raise ValueError(
            f"{where} has no image. Build it:\n"
            f"  docker build --tag {name} {shlex.quote(str(where))}\n"
            f"and name it in the images given to load:\n"
            f"  {{Path({str(where)!r}): {name!r}}}"
        )
    if compose.is_file():
        project = ComposeProject(
            root=where,
            file=compose.name,
            image=image,
            variables={name: value for name, value in variables.items() if value is not None},
        )
    return RuntimeConfig(
        image=None if project else image,
        compose=project,
        command=["sh", "-c", "sleep infinity"],
        env=settings.env,
        networks=networks,
        resources=RuntimeResources(
            cpu=settings.cpus,
            memory_mb=settings.memory_mb,
            storage_mb=settings.storage_mb,
            gpu=RuntimeGPU(type=settings.gpu_types, count=settings.gpus) if settings.gpus else None,
        ),
        limits=RuntimeLimits(startup_timeout_s=math.ceil(settings.build_timeout_sec)),
    )


def _limit(name: str, *phases: Network) -> dict[str, list[str] | None]:
    return next(({name: phase.hosts} for phase in phases if phase.network_mode), {})


def _to_hand_over(declared: Sequence[ArtifactTable]) -> list[ArtifactTable]:
    published = PurePosixPath("/logs/artifacts")
    if not any(PurePosixPath(a.source) == published and a.service == "main" for a in declared):
        declared = [ArtifactTable(source=str(published)), *declared]
    found: dict[PurePosixPath, ArtifactTable] = {}
    for artifact in sorted(declared, key=lambda each: each.service != "main"):
        path = PurePosixPath(artifact.source)
        if not any(path.is_relative_to(other) or other.is_relative_to(path) for other in found):
            found[path] = artifact
    return list(found.values())


def _solution(folders: Sequence[Path], env: Mapping[str, str]) -> Solution[Command] | None:
    for folder in folders:
        if (folder / "solve.sh").is_file():
            files = [
                File(
                    path=f"/solution/{file.relative_to(folder).as_posix()}",
                    content=file.read_bytes(),
                    executable=file.name == "solve.sh" or os.access(file, os.X_OK),
                )
                for file in sorted(folder.rglob("*"))
                if file.is_file()
            ]
            env = {"DEBIAN_FRONTEND": "noninteractive", **env}
            return Solution(actions=[Command(files=files, command="/solution/solve.sh", env=env)])
    return None
