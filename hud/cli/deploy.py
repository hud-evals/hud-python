from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from dotenv import dotenv_values

from hud.cli import AuthScope, CliError, DirectoryLink, DirectoryState, Result, console
from hud.cli.builds import (
    BuildRequest,
    RegistryEnvironment,
    log_lines,
    pack,
    start_build,
    wait_for_build,
)
from hud.cli.platform_row import stored_config
from hud.cli.project import PROJECT_OPTION_HELP, Placement
from hud.command import key_values
from hud.types.runtime import RuntimeConfig
from hud.utils.exceptions import HudRequestError
from hud.utils.naming import normalize_environment_name
from hud.utils.platform import PlatformClient
from hud.utils.process import inherit_environment

DEPLOY_HELP = """Build an environment on the HUD platform and stream the build logs.

Uploads the given folder, or the folder of the given file. The name comes from
Environment("...") in that file, or in the folder's env.py. Set Compose and other run
settings with --runtime-config.

[not dim]Examples:
    hud deploy
    hud deploy --name judge
    hud deploy --yes --json
    hud deploy --dry-run --json[/not dim]"""


def _environment_name(file: Path, name: str | None) -> str:
    if not file.is_file():
        raise ValueError(f"no environment to deploy: there is no file at {file}")
    names: set[str] = set()
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"), file)):
        if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "Environment":
            given = [*node.args[:1], *(word.value for word in node.keywords if word.arg == "name")]
            names |= {ast.literal_eval(value) for value in given if isinstance(value, ast.Constant)}
    found = ", ".join(sorted(names))
    if name is not None:
        if names and name not in names:
            raise ValueError(f"no environment is named {name!r} in {file}; it declares {found}")
        return name
    if not names:
        raise ValueError(f"{file} declares no Environment by a literal name; pass --name")
    if len(names) > 1:
        raise ValueError(f"{file} declares several environments ({found}); pass --name")
    return names.pop()


def _runtime_config(file: Path, folder: Path) -> RuntimeConfig:
    file = file.expanduser()
    config = RuntimeConfig.model_validate_json(file.read_text(encoding="utf-8"))
    if not config.model_fields_set:
        raise ValueError("--runtime-config must set at least one field.")
    if config.compose is not None:
        root = (file.parent / config.compose.root).resolve()
        if root != folder:
            raise ValueError(
                f"--runtime-config has the Compose root {root}, but hud deploy uploads "
                f"{folder}, and the platform finds the Compose file by its place there; set "
                "root to that folder and file to the place."
            )
    return config


def _build_secrets(options: list[str], folder: Path) -> dict[str, str]:
    environment = inherit_environment()
    secrets: dict[str, str] = {}
    for option in options:
        match dict(key_values(option.split(","), label="--secret")):
            case {"id": secret, "env": variable}:
                if variable not in environment:
                    raise ValueError(f"--secret {option}: {variable} is not set")
                secrets[secret] = environment[variable]
            case {"id": secret, "src": source}:
                secrets[secret] = (folder / Path(source).expanduser()).read_text(encoding="utf-8")
            case _:
                raise ValueError(
                    f"--secret takes id=NAME,env=VARIABLE or id=NAME,src=FILE, got {option!r}"
                )
    return secrets


def _variables(
    folder: Path, env_file: str | None, env: list[str], *, offer_dotenv: bool
) -> dict[str, str]:
    file = None if env_file is None else Path(env_file)
    if offer_dotenv:
        if not sys.stdin.isatty():
            raise CliError(
                "usage",
                "Choose whether to seed registry secrets from .env before deploying.",
                suggestion="Pass --env-file .env to upsert them, or --no-env to skip.",
            )
        if console.confirm(
            "Seed registry secrets from .env? (upsert; encrypted at rest)", default=False
        ):
            file = folder / ".env"
    variables: dict[str, str] = {}
    if file is not None:
        with file.open(encoding="utf-8") as lines:
            values = dotenv_values(stream=lines, interpolate=False)
        variables = {key: value for key, value in values.items() if value is not None}
    return variables | dict(key_values(env, label="--env"))


async def deploy_command(
    directory: str = typer.Argument(
        ".", help="A folder with an env.py, or the file that declares the environment"
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Environment name, when the file declares several or computes it.",
    ),
    env: list[str] | None = typer.Option(
        None,
        "--env",
        "-e",
        help="Environment variable (KEY=VALUE, repeatable)",
    ),
    env_file: str | None = typer.Option(
        None,
        "--env-file",
        help="Upsert registry secrets from this file. Keys omitted from the file are kept.",
    ),
    *,
    no_env: Annotated[
        bool,
        typer.Option(
            "--no-env",
            help="Skip seeding registry secrets from a local .env on first deploy.",
        ),
    ] = False,
    build_args: list[str] | None = typer.Option(
        None,
        "--build-arg",
        help="Docker build argument (KEY=VALUE, repeatable)",
    ),
    secrets: list[str] | None = typer.Option(
        None,
        "--secret",
        help="Docker build secret, e.g. --secret id=GITHUB_TOKEN,env=GITHUB_TOKEN",
    ),
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Disable build cache",
        ),
    ] = False,
    registry_id: str | None = typer.Option(
        None,
        "--registry-id",
        help="Existing registry ID for rebuilds (advanced)",
        hidden=True,
    ),
    project: str | None = typer.Option(
        None,
        "--project",
        help=PROJECT_OPTION_HELP,
    ),
    runtime: Literal["hud", "modal"] | None = typer.Option(
        None,
        "--runtime",
        case_sensitive=False,
        help="Persist a registry default runtime for tasks that do not specify one: hud or modal",
    ),
    runtime_config: str | None = typer.Option(
        None,
        "--runtime-config",
        help="Path to a JSON RuntimeConfig for hosted runs",
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the planned action without making changes.")
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompts (required in non-interactive terminals).",
        ),
    ] = False,
) -> Any:
    async with PlatformClient() as platform:
        source = Path(directory).expanduser().resolve()
        file = source / "env.py" if source.is_dir() else source
        folder = file.parent
        name = _environment_name(file, name)
        if registry_id is not None:
            try:
                found = await platform.get(f"/registry/{registry_id}", RegistryEnvironment)
            except HudRequestError as exc:
                raise CliError.from_http(
                    exc, resource="Environment", input={"registry_id": registry_id}
                ) from exc
            if normalize_environment_name(name) != found.name:
                raise CliError(
                    "usage",
                    f"This environment is named {name!r}, but --registry-id is {found.name!r}.",
                    suggestion="Rename the environment, or drop --registry-id to deploy by name.",
                    input={"registry_id": registry_id, "name": name},
                )
        state = DirectoryState(await AuthScope.resolve(platform), folder)
        link = state.load()
        placement = await Placement.resolve(platform, link, flag=project)
        placement.require_writable()

        config = None if runtime_config is None else _runtime_config(Path(runtime_config), folder)
        build_secrets = _build_secrets(secrets or [], folder)
        first_deploy = link.registry_id is None and registry_id is None
        has_dotenv = not no_env and env_file is None and (folder / ".env").is_file()
        if has_dotenv and not first_deploy:
            console.info("The platform keeps its variables; --env-file .env updates them.")
        variables = _variables(
            folder, env_file, env or [], offer_dotenv=has_dotenv and first_deploy and not dry_run
        )
        arguments = dict(key_values(build_args or [], label="--build-arg"))
        if dry_run:
            console.info(f"Would deploy {name}")
            return {
                "dry_run": True,
                "action": "deploy",
                "name": name,
                "registry_id": registry_id,
                "runtime": runtime,
                "env_var_keys": sorted(variables),
                "build_arg_keys": sorted(arguments),
                "dotenv_pending": has_dotenv and first_deploy,
            }
        console.confirm_or_abort(f"Deploy {name}?", yes=yes, default=True)

        request = BuildRequest(
            name=name,
            registry_id=registry_id,
            project_id=placement.project_id,
            no_cache=no_cache,
            runtime_provider=runtime,
            runtime_config=None if config is None else stored_config(config),
            environment_variables=variables or None,
            build_args=arguments or None,
            build_secrets=build_secrets or None,
        )
        with tempfile.TemporaryDirectory(prefix="hud-deploy-") as temporary:
            context = Path(temporary) / "context.tar.gz"
            pack(folder, context)
            console.progress_message(f"Uploading {folder} ({context.stat().st_size} bytes)...")
            build = await start_build(platform, context, request)
        if registry_id is None and project is None:
            state.update(DirectoryLink(registry_id=build.registry_id))
        console.section_title(f"Build {build.id}")
        async for line in log_lines(platform, build):
            console.info(line)
        ended = await wait_for_build(platform, build)

    summary = {
        "Environment": name,
        "Status": ended.status,
        "Version": str(ended.version or ""),
        "Image": ended.uri or "",
        "Error": ended.error_message or "",
    }
    if ended.manifest is not None:
        summary["Tasks"] = ", ".join(task.id for task in ended.manifest.tasks)
        summary["Capabilities"] = ", ".join(one.name for one in ended.manifest.capabilities)
    shown = {label: value for label, value in summary.items() if value}
    console.stderr.print(console.key_value_table(shown))
    console.info(f"{platform.settings.web_url}/environments/{build.registry_id}")
    succeeded = ended.status == "SUCCEEDED"
    result = {
        "success": succeeded,
        "action": "deploy",
        "name": name,
        "build_id": build.id,
        "registry_id": str(build.registry_id),
        "status": ended.status,
        "details": ended.model_dump(mode="json", exclude_unset=True),
    }
    return result if succeeded else Result(result)
