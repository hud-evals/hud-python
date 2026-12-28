# Migrating to hud 0.7

What changes for code written against hud 0.6, and what to use instead.

An environment image and the SDK that drives it must be on the same line: a 0.6 SDK cannot run a 0.7
image, and a 0.7 SDK cannot run a 0.6 image. Rebuild your images when you upgrade.

## Running tasks

```python
# 0.6
job = await task.run(agent)

# 0.7
trace = await hud.rollout(task, agent, runtime=LocalRuntime(env))
```

| 0.6 | 0.7 |
|---|---|
| `Task(env=..., id=..., args=...)` | `hud.HudTask(env=..., id=..., args=...)`; `Task` is the base class of every task format |
| `task.run(agent, runtime=...)` | `hud.rollout(task, agent, runtime=...)`, which returns the `Trace`, or `Taskset.run` |
| `taskset.run(agent)` | `taskset.run(agent, runtime=...)`; `runtime=` is required |
| `Taskset.from_module(path)` | `Taskset.from_file(path)` |
| `Taskset.from_file("tasks.json")` | `Taskset.from_file("tasks.json", HudTask)`; the rows of a JSON or JSONL file do not name their class. A Python file needs none; if you pass one, each of its tasks must be of that class |
| A Python tasks file may keep its tasks in any variable | List them in `tasks`, a list or a `Taskset`; no other variable is read |
| A folder in place of a tasks file, in `Taskset.from_file`, `hud eval` and `hud sync tasks` | Give the file. With tasks in several files, list them all in one `tasks.py`, which is the default of `hud sync tasks` and `python -m hud.run` |
| `Taskset.from_api(name)` | `hud sync tasks <name> --export tasks.json`, then `Taskset.from_file("tasks.json", HudTask)`. The file does not hold the taskset's id; `Taskset(name, rows, taskset_id=...)` is how a local run still shows under its taskset on the platform |
| `taskset.items()` | `taskset.tasks.items()` |
| `taskset.environment_names()` | Removed; read `env` from each task and its `verifier` |
| `task.columns` | `task.metadata` |
| `task.validation` | `task.solution`, a `Solution(actions=[...], answer=...)` of `Command` and `MCPCall` actions; any other action, or a misspelled field, is refused when the row loads |
| Changing a task's fields after it is built | Tasks are frozen; use `task.model_copy(update={...})` |
| `timeout_seconds` in an agent's config or a task's `agent_config` | `Task.timeout`, `agent_timeout=` or `hud eval --agent-timeout` |
| `agent_config={"model": ...}` on a task, applied only in hosted runs | `agent_config=LLMConfig(model=...)`, applied in every run |
| `rollout(..., connections=...)` | Removed |
| `Job.start(...)` | `Job(name=...)`, passed as `job=` |

## Agents

The built-in agents run a coding CLI inside the environment's `ssh` workspace. An environment without
a workspace needs an agent of your own.

| 0.6 | 0.7 |
|---|---|
| `ClaudeAgent`, `ClaudeConfig` (agent type `claude`) | `ClaudeCLIAgent`, `ClaudeCLIConfig`; `claude` runs Claude Code, and `claude_cli` is gone |
| `OpenAIAgent`, `OpenAIConfig` (`openai`) | `CodexCLIAgent`, `CodexCLIConfig`; `codex` replaces `openai` and `codex_cli` |
| `OpenAIChatAgent`, `OpenAIChatConfig` (`openai_compatible`) | `PiAgent`, `PiConfig`; `pi` replaces `openai_compatible`. `base_url` and `api_key` move to `OPENAI_BASE_URL` and `OPENAI_API_KEY` |
| `GeminiAgent`, `GeminiConfig` (`gemini`) | Removed; there is no Gemini CLI agent |
| `NoopAgent`, `NoopConfig` (`noop`) | `NoneAgent` (`none`), which ignores its settings |
| `OracleAgent`, `OracleConfig` (`oracle`), which reads `task.validation` | `OracleAgent`, which ignores its settings and reads `task.solution`; a task without one is refused before anything runs |
| `SSHStep(files=..., command=..., env=...)`, `MCPStep(tool=..., arguments=...)` | `Command(files=..., command=..., env=...)`, `MCPCall(name=..., arguments=...)` from `hud.capabilities` |
| An oracle step takes the environment's only `ssh` or `mcp` capability | `capability="..."` on an action picks one where there are several |
| `SolutionFile(path=..., content=...)`, under `/solution` in a sandboxed workspace only | `File(path=..., content=b"...")` from `hud.capabilities`, at any absolute path the agent's user can write; an unsandboxed workspace writes it on the host |
| `ToolAgent`, `ToolAgentConfig`, `hud.agents.tools` | An `Agent` subclass that records its steps with `run.record(step)` |
| `max_steps`, `hud eval --max-steps` | A time limit: `Task.timeout`, `agent_timeout=` or `--agent-timeout` |
| `hud eval --auto-respond` | Removed; each CLI runs its own loop |
| `checkpoint_name` in an agent's config | `model` |
| `env` in a CLI agent's config | `cli_settings`, the CLI's own settings under its own names: Claude Code's `settings.json` (variables go in its `env`), Codex's `config.toml` or Pi's `settings.json`. Where the agent sets the same thing, such as the model, the agent's value is used, except for variables in Claude Code's `env` |
| A setting a built-in agent does not have is ignored | It is refused by name, in a task's `agent_config` too |
| `system_prompt="..."` replaces Claude Code's own prompt | It is added to it; `SystemPrompt(text="...", replace=True)` replaces it |
| `AgentType` | `AGENTS` from `hud.agents`, each agent's class by its name |
| `create_agent("claude-sonnet-4-6")` | `ClaudeCLIAgent(ClaudeCLIConfig(model="claude-sonnet-4-6"))`, with the config from `hud.agents.types`. An agent uses your provider key when one is set, else the HUD gateway; `gateway=True` in its config always uses the gateway |
| `build_model_client`, `build_gateway_client(provider)` | The provider's own client with your provider key, or `openai.AsyncOpenAI(base_url="https://inference.hud.ai", api_key=...)` with your `HUD_API_KEY` |
| The `bedrock` extra, `GEMINI_API_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | Removed with the agents that read them |

### Your own agent

`__call__` declares the prompt and the capabilities it takes, instead of reading them from `run`:

```python
# 0.6
class MyAgent(Agent):
    async def __call__(self, run: Run) -> None:
        shell = await run.client.open("ssh")
        run.trace.content = await solve(run.prompt_text, shell)


# 0.7
class MyAgent(Agent):
    async def __call__(self, run: Run, prompt: str, shell: SSH) -> None:
        async with shell.open() as ssh:
            run.trace.content = await solve(prompt, ssh)
```

A task that cannot supply a parameter ends as an error before the agent runs.

| 0.6 | 0.7 |
|---|---|
| `Agent` from `hud.agents` | `Agent` from `hud` |
| `run.prompt_text` | A `str` parameter |
| `run.prompt_messages` | A `list[PromptMessage]` parameter |
| `run.client.open(protocol)` | A parameter typed `SSH`, `MCP` or `RFB`, opened with its `open()`; `list[MCP]` takes any number |
| `run.client.binding(protocol)` | The same parameter's `url` |
| The oracle alone receives the task's solution | A parameter typed `Solution` |
| `register_client` | A `Capability` subclass for your protocol, with its own `open()` |
| `config_cls = MyConfig` | `class MyAgent(Agent[MyConfig])` |
| A live object or a secret in an agent's config | An attribute the agent sets in its `__init__`. Settings are data: one the config does not declare must be a JSON value |
| Changing a config after it is built | Configs are frozen: build another. `config.model_copy(update={...})` does not check what it is given |
| `agent.dump()` returns the settings; `MyAgent.load(settings)` | `agent.dump()` returns `{"type": ..., "config": ...}`, the agent's class name and its settings, as `trace.agent` holds them; `MyAgent.load(saved)` takes that. From plain settings, `MyAgent(MyConfig(...))` |
| `AgentConfig` has `model`, `model_name` and `gateway` | `LLMConfig` from `hud.agents.types` has them; `AgentConfig` moves to `hud.types` |

## Grading

| 0.6 | 0.7 |
|---|---|
| `EvaluationResult(...)` | `hud.Grade(...)` |
| Yielding a grade with `isError=True` or `is_error=True` | Raise; the run ends as an error with no grade |
| A template that ends without yielding a reward scores 0.0 | The run ends as an error with no grade |
| `combine_any`, `combine_all` | `SubScore(name=..., value=max(...), children=subscores)`, or `min(...)` |
| `Grade.evaluation`, `Trace.evaluation` | `grade.to_summary()` |
| Subscores that do not add up to the grade's reward | An error, where 0.6 warned |
| `combine` with positive weights that do not sum to 1.0 | `ValueError`, where 0.6 warned |
| `LLMJudgeGrader` with a negative weight | `ValueError`, where 0.6 warned |
| `LLMJudgeGrader` scores 0.0 when every weight is 0 | `ValueError` |
| A Harbor verifier that times out or writes no numeric reward leaves the run ungraded | It scores 0, with the reason in the grade |

## Results and traces

A run that was never graded is no longer reported as a run that scored 0.

| 0.6 | 0.7 |
|---|---|
| `trace.reward` is 0.0 on an ungraded run | `trace.reward` and `trace.grade` are `None` |
| `Grade.is_error`, `Grade.ungraded()` | `trace.grade is None` |
| `Job.reward` is 0.0 when nothing was graded | `ValueError` |
| `hud eval --json` reports 0.0 for `reward` and `mean_reward` when nothing was graded | `mean_reward` is `null`; a hosted run whose grader failed has a `grade_error` |
| `trace.stop_reason == "timeout"` | `trace.status == "timeout"` |
| A local run reports its agent's model | It reports all of the agent's settings, custom agents' included, and keeps them in `trace.agent`. They are stored as written, and anyone who can open the trace can read them. A secret the agent's shell needs goes in `env.workspace(env=...)`; a custom agent reads its own in its `__init__`, and a `SecretStr` setting is saved masked |
| `trace.is_truncated`, `AgentStep.stop_reason` | The step's `finish_reason`: `stop`, `length`, `tool_calls`, `refusal` or `error`, for every agent |
| `len(trace)` | `len(trace.steps)` |
| `trace.record(step)`, `Step.emit`, `hud.instrument`, `hud.telemetry.instrument` | `run.record(step)` |
| `Step(source="user", messages=...)`, `Step(source="task", task_call=...)` | `UserStep(messages=...)`, `TaskStep(task_call=...)`; an error is a `SystemStep(error=...)` |
| Changing a step after it is built | Steps are frozen |
| Timestamps are ISO strings | `datetime` values; their JSON is the same |
| `ToolResult.call_id` | `ToolStep.call.id` |
| `ToolCall` is changed after it is built, and has a random `id` unless given one | It is frozen, and its `id` is `None` unless given one |
| `ToolResult.isError`, `ToolResult.structuredContent` | `is_error`, `structured_content`, in Python and in JSON |
| `mimeType` on `ImageContent`, `AudioContent`, `ResourceLink` and an embedded resource's contents | `mime_type`, in Python and in JSON |
| `HudException` | `HudError`, in `hud.utils.exceptions` |
| `AgentStep.done`, `AgentStep.citations`, `Citation`, `SubagentStep`, `Trace.failed` | Removed |

## Environments and capabilities

| 0.6 | 0.7 |
|---|---|
| `Capability.ssh(...)`, `Capability.mcp(...)`, `Capability.rfb(...)` | `SSH(...)`, `MCP(...)`, `RFB(...)` from `hud.capabilities`; `name` is required, and `url` needs a host and a port |
| `Capability.cdp(...)` | A `Capability` subclass, as the [browser-use cookbook](../cookbooks/browser-use) has |
| `capability.params["shell"]` | `ssh.shell`; each setting is a field |
| A version in a protocol id, such as `cdp/1.3` | The bare name, such as `cdp` |
| `Tool.inputSchema` | `Tool.input_schema`, in Python and in JSON |
| MCP over websocket | Removed; use streamable HTTP or SSE |
| `Connection(capability="ssh", ...)` | The capability's own name; a workspace is `shell` unless you name it |
| A first yield that is a dict | `yield Setup(prompt, capabilities=[...])` |
| `PromptArg`, `DataFileArg`, `DataFilesArg`, `GradingArg` | `Field(json_schema_extra={"x-hud-hint": ...})` on the argument |
| A JSON string sent for a list or object argument is parsed | It is refused; send the value itself |
| `Workspace(host_key_path=..., authorized_client_keys=...)` | Removed; the workspace generates its keys |
| `HUD_FILE_TRACKING_ENABLED`, `HUD_FILE_TRACKING_INTERVAL` | `env.workspace(..., track_files=False)` turns tracking off |
| A `Mount` option its kind does not use is ignored | `ValueError`: `optional` is for `ro` and `rw`, `mode` for `tmpfs` |
| A `guest_path` is ignored where bubblewrap cannot run | An error at start; leave it unset to serve the root at its own path |
| `load_environment("env.py", name="judge")` | `load_environment("env.py:judge")` |
| `load_environment("envs")`, a folder or a module | `load_environment("envs/env.py")`, or `"envs:env"` for the `env` of a module |
| An environment is found through the tasks and templates of a file | It is found in the file, then in the `env.py` beside it; import it there |
| `RFBClient.screenshot(encoding)` | `RFBClient.screenshot(mime_type, quality=..., region=...)` |

## Runtimes and clients

| 0.6 | 0.7 |
|---|---|
| `LocalRuntime("env.py")` | `LocalRuntime(env)` with the environment imported, or `SubprocessRuntime("env.py")` |
| `SubprocessRuntime(env)`, or a folder | `SubprocessRuntime("env.py")`; add the environment's name when the file has several |
| `HUDRuntime()` | `hud.rollout(task.at("hud"), agent)`, with no `runtime=` |
| `HUDRuntime(runtime_url=...)` | The `HUD_RUNTIME_URL` variable |
| `Shared` keeps one host per environment and runtime config | One host per runtime config; use one `Shared` per environment |
| `Shared` runs Harbor tasks on one host | Refused, because one run would see another's files and network limits. Each run of a Harbor task gets a runtime of its own |
| `Shared` stops a host that reached its `run_timeout_s` before it starts the next | The host takes no new runs, and stops when the `Shared` closes |
| `taskset.run(agent, runtime=HostedRuntime())` | `hud eval <source> <agent> --runtime hosted`, which takes `--agent-timeout` and no `rollout_timeout` |
| `Runtime(url)` for an environment that is already served | `hud.rollout(task.at("tcp://host:port"), agent)`, with no `runtime=` |
| A runtime of your own yields `Runtime(url)` | It yields a `Runtime` subclass, a machine that runs commands, copies files and opens connections, as the [Daytona cookbook](../cookbooks/daytona) has |
| `Runtime.snapshot_session`, `Runtime.restore_session` | Removed; see the next row |
| A verifier with its own `runtime_config` starts after the agent's environment stops, and finds the files of its session | It starts while the agent's environment still runs. It gets the agent's answer and no files, so a grader that reads files belongs in the agent's environment: leave out the verifier's `runtime_config` |
| Changing a `RuntimeConfig` after it is built | It is frozen; use `with_overrides(...)` |
| `ComposeConfig.from_file(path)` | Removed; Docker Compose reads the file |
| `ComposeProject(document="app/compose.yaml", root=".")` | `ComposeProject(root=Path("."), file="app/compose.yaml")`. `root` is required, and `file` is `compose.yaml` when left out |
| `hud deploy` and hosted runs send the Compose file's contents, filled in from the `.env` beside it | They send the file's place in the deployed folder, which must be the Compose root. Set the file's variables with `hud deploy --env-file` |
| A Compose task uploaded without a `root` | `hud` can no longer download it; upload it again from its source with `hud sync tasks` |
| `hud.connect`, `hud.clients` | `async with task.session(runtime, run_id) as client`; `HudProtocolError` from `hud.environment` |
| `client.start_task(...)`, `client.grade(payload)` | `client.setup(task_id, args)`, `client.grade(task_id, args, rollouts)` |
| `DockerRuntime(env_vars=...)` | `RuntimeConfig(env=...)`, in the runtime's `runtime_config` or the task's |
| `DockerRuntime(bind_mounts=...)` | `RuntimeConfig(volumes=[Volume(...)])`, which mounts named Docker volumes read-only |
| `DockerRuntime(run_args=...)` | Removed; put what the container needs in a Compose file |
| `DockerRuntime(compose_service_socket=...)`, `ComposeProject(service_access=...)` | Removed; mount the socket in the Compose file |
| `ModalRuntime("name")`, an image published on Modal | `ModalRuntime(modal.Image.from_name("name"))`; a string is now a registry image |
| `ModalRuntime(image=...)` | `ModalRuntime(image)` |
| `ModalRuntime(command=..., env_vars=..., workdir=...)` | `RuntimeConfig(command=[...], env=...)`; set the folder in the image |
| `ModalRuntime(app_name=...)`, `sandbox_secrets=` | `app=`, a name or a `modal.App`; `secrets=` |
| `DockerRuntime(port=...)`, `ModalRuntime(port=...)` | Removed; the environment serves on 8765 |
| `ModalRuntime` starts the image with `hud serve` | The image's own command starts, as on Docker. Give an image that has none a command, or set `RuntimeConfig(command=[...])` |
| `hud.settings.settings` | `PlatformClient.from_settings()` from `hud.utils.platform` |

## Harbor tasks

`harbor.load` replaces `harbor.adapt`. A task runs on its own image, with no HUD image around it, and
its `task.toml` is followed as Harbor follows it.

```python
# 0.6
taskset = harbor.adapt("tasks/say-hello").taskset

# 0.7: docker build --tag say-hello tasks/say-hello/environment
folder = Path("tasks/say-hello")
task = harbor.load(folder, {folder / "environment": "say-hello"})
trace = await hud.rollout(task, agent, runtime=DockerRuntime())
```

| 0.6 | 0.7 |
|---|---|
| `adapt` builds each task's images | Build each `Dockerfile` that has no `docker_image` in `task.toml`, and give `load` the image of its folder. Compose builds the services that say `build:` |
| `adapt(folder)` takes a dataset | `load` takes one task's folder |
| A task of several steps is refused | Its steps run in order in one container |
| A verifier with a container of its own starts after the task's stops | It starts while the task's still runs |
| Processes that the agent left behind are stopped before the tests | They keep running, as in Harbor, so tests can call a server the agent started. One can also write the reward file, so a task that cannot trust its agent needs a separate verifier |
| Artifacts are made readable to the verifier's user | They keep the mode the agent gave them, and belong to root |
| A symbolic link among the artifacts, or a failed `collect` command, leaves the run ungraded | An artifact that is itself a link out of its folder scores 0, and such a link inside a folder is left out; a failed `collect` command is in the trace, and grading goes on |
| A `collect` command with no `timeout_sec` gets 600 seconds | It gets 60, as in Harbor |
| Variables in `[agent.env]` reach the agent | They are ignored, as in Harbor; set them in `[environment.env]` |
| An agent outside the container can use the task's MCP servers | Only one that runs in the container can, such as the CLI agents |

A task that limits its network limits every Compose service that declares no `networks` or
`network_mode` of its own, as Harbor does. These services share one network with `main` for the
whole run, so two of them cannot listen on the same port, and only `main` can set `hostname`, `dns`
or `extra_hosts`. None of them can use `links`. They reach each other by name or on `127.0.0.1`. A
service that declares its own network stays open, so an agent may reach the internet through one
that forwards for it. A task is refused when a limited service could lift the limits: with
`privileged`, the Docker socket, or a capability such as `NET_ADMIN`. It is also refused when `main`
uses `network_mode: host` or another container's network.

A step's `workdir` files are copied in with their modes and belong to root. A file that an agent with
another user must change needs a mode that allows it; `setup.sh` runs as that user and cannot change it.

On Modal, an allowed host is reached only over TLS on port 443. On Docker any port works.

`load` refuses what it does not follow yet: `memory` and `storage` written as text, `tpu`, `skills_dir`,
MCP servers that use `stdio` or `headers`, `min_reward` for a reward other than `reward`, and a step
that starts from a `trajectory.json`. A Compose file that mounts the log folders by Harbor's older
variables, such as `HOST_VERIFIER_LOGS_PATH`, does not start.

## Import paths

| Name | 0.6 | 0.7 |
|---|---|---|
| `Grade`, `Job`, `Run`, `Task`, `Taskset`, `Trace` | `hud.eval` | `hud` |
| `rollout` | `hud.eval`, `hud.eval.run` | `hud` |
| `LocalRuntime`, `DockerRuntime` and the other runtimes | `hud.runtime`, `hud`, `hud.eval` | `hud.runtimes` |
| `Runtime`, `Provider`, `RuntimeConfig` and its parts, `ComposeProject`, `Volume` | `hud.runtime` | `hud.types` |
| `Capability` | `hud.capabilities`, `hud.environment` | `hud.types` |
| `Connection` | `hud` | `hud.capabilities` |
| `SubScore` | `hud.graders` | `hud.types` |
| `Tool` | `hud.types` | `hud.capabilities` |
| `Peer` | `hud.environment` | `hud.environment.egress` |
| `taskset_id_for` | `hud.eval.taskset` | `hud.cli.tasksets`, as `find_taskset`, which returns the taskset's record |
| `DEFAULT_SYSTEM_MOUNTS`, `MountKind` | `hud.environment` | `hud.environment.workspace` |
| `SyncPlan` | `hud`, `hud.eval`, `hud.eval.sync` | `hud.cli.tasksets` |
| `HUDConsole` | `hud.utils.hud_console` | The functions of `hud.cli.console`: `console.info("done")` writes to stderr, and `console.stdout` is the Rich console for stdout. `select` takes a dictionary of labels to values, and starts on the first |

## Settings

Only the `hud` command reads the current directory's `.env` and `~/.hud/.env`, where `hud set` saves,
and it takes only the names that start with `HUD_`.
A script that imports `hud`, and `python -m hud.run`, read the process environment alone, so without
`HUD_API_KEY` there they run signed out. Export the variables, or start with
`uv run --env-file .env`.

| 0.6 | 0.7 |
|---|---|
| `HUD_TELEMETRY_LOCAL_DIR` | `HUD_TRACE_DIR` |
| `hud set ANTHROPIC_API_KEY=...` | Refused, as is any other name that does not start with `HUD_`; export the variable instead |
| `HUD_SKIP_VERSION_CHECK` | Removed; `hud` checks for a new version only in a terminal, and never under `CI` |

## Python

hud 0.7 needs Python 3.12 to 3.15; 0.6 keeps 3.11. An image that runs `hud serve` on Python 3.11 needs a
newer base image, such as `python:3.12-slim`.

`ContentBlock` and `TraceStatus` in `hud.types` are now `type` aliases, so `isinstance` and `get_args`
need their value: `isinstance(block, ContentBlock.__value__)`.

## Training

`hud.train`, `TrainingClient`, the `train` extra, `HUD_RL_URL` and `hud models fork`, `checkpoints` and
`head` are removed. Train with your own trainer on HUD rollouts, as the
[Fireworks cookbook](../cookbooks/fireworks-rl-training) does.

## Command line

`hud eval` starts runs only on the HUD platform. A command in the library runs them on your machine:

```bash
# 0.6
hud eval tasks.py claude

# 0.7
python -m hud.run tasks.py claude                 # on this machine
hud eval tasks.py claude --runtime hosted         # on the platform
```

`hud eval` refuses a tasks file without `--runtime hosted`, so an old command never starts a paid run.
A platform taskset still runs hosted by default.

| 0.6 | 0.7 |
|---|---|
| `hud eval --runtime local`, `docker`, `modal`, `hud` or a `tcp://` url | `python -m hud.run` with the same `--runtime`; `local` is the default. It takes a file, so export a platform taskset first with `hud sync tasks <name> --export tasks.json` |
| `hud eval` with no source picks a JSON file | Name the source; `python -m hud.run claude` runs `tasks.py` |
| `hud eval --remote` | `hud eval --runtime hosted` |
| `hud eval --dry-run --json` repeats the command's options | It gives `dry_run`, `action`, `source` and `tasks` |
| The results of `hud eval --json` | `job_id`, `mean_reward` and `traces`: the platform's row for each run, with `task_slug`, `status`, `reward`, `error` and `grade_error`. A run it never took has the status `refused` |
| `source`, `elapsed_seconds` and each run's `task_id` in the results of a local run | Removed from `python -m hud.run --json`, which keeps the rest of the old form |
| `hud eval --full` | `--all` |
| `hud eval --group-size` | `--group` |
| `hud eval --verbose` shows the agent's log, `--very-verbose` more of it | `--verbose` shows everything `hud` logs |
| `hud eval --yes`, `--dry-run` on a local run | `python -m hud.run` asks nothing; `hud eval <source> --runtime hosted --all --dry-run` lists the rows |
| `hud eval` prints tables of its settings and of each run's prompt and answer | It prints a line for each run, with its reward, task and trace; `hud trace get <id>` prints the rest |
| `hud eval <source> <model>` | `hud eval <source> <agent> --model <model>`; `hud models list` shows the agent for each model |
| The last `--config` value for a key wins, and `--model` wins over `--config model=` | A setting given two different values is refused |
| `hud eval --gateway`, `-g` | `--config gateway=true` |
| `hud models list` shows `openai` or `openai_compatible` as a model's agent | It shows the agent that runs it, such as `codex` or `pi`, or none; with `--json`, `agent` replaces `sdk_agent_type` |
| `--config <agent>.key=value` | `--config key=value`; drop the agent's name |
| `--task-ids` takes a task's slug, index or id, and leaves out one that matches no task | It takes a slug or an index, and refuses one that matches no task |
| `hud serve env`, `hud serve <folder>` | `hud serve env.py`, the default, or `hud serve env:env` |
| `hud deploy` looks for `Environment("...")` in every Python file of the folder | It reads the folder's `env.py`, or the file you give it. Pass `--name` when the name is computed |
| `hud deploy --json` gives the same keys with and without `--dry-run` | A deploy leaves out `dry_run`, `runtime`, `env_var_keys`, `build_arg_keys` and `dotenv_pending`; a dry run leaves out `success`, `build_id`, `status` and `details` |
| `.hud_eval.toml` | Flags and `--config key=<json>` |
| `hud init --preset`, `-p` | `--template`, `-t` |
| `hud task list` | `hud eval <source> --runtime hosted --all --dry-run` |
| `hud task start`, `hud task grade` | `hud serve`, then `python -m hud.run <source> <agent> --runtime tcp://host:port` |
| `hud sync env` | Removed; `hud deploy` links the directory it deploys |
| `hud jobs <id>`, `hud trace <id>` | `hud jobs get <id>`, `hud trace get <id>` |
| `hud jobs`, `hud qa`, `hud sync` on their own | `hud jobs list`, `hud qa list`, `hud sync tasks` |
| `hud project create -C <dir>`, `hud project use -C <dir>` | `hud project -C <dir> create`, `hud project -C <dir> use` |
| `hud cancel` | `hud jobs cancel` |
| `hud --version` | `hud version` |
| A `.hud/config.json` written by hud 0.6.17 or earlier | Refused; delete it and link the directory again |
