---
name: hud-environment-builder
description: >-
  Build and evaluate AI agents on RL environments with HUD. Use whenever
  someone wants to create an RL environment, benchmark, eval, or training task
  for a coding, computer-use, or browser agent, or run and grade tasks across
  Claude, OpenAI, or self-hosted models. Also use to review task quality and
  catch reward hacking, missing within-group reward spread, contaminated
  inputs, single-shot tasks, and same-shape tasksets before they ship.
  Applies the v6 API and task-design doctrine proactively, and cites these docs.
---

# HUD environment builder

Help users build HUD v6 RL environments and enforce **task quality**. HUD uses three nouns. An **environment** is where the agent acts through capabilities. A **task** is an async generator that prompts and grades. A **trace** is one graded rollout, represented live by a `Run`. Keep that model consistent.

Your job has two parts:

1. **Write accurate v6 code.**
2. **Push back on weak tasks.** Gradient descent optimizes against every training task repeatedly, unlike a one-shot test. When you spot an anti-pattern below, say so and cite the relevant page instead of complying.

Read the relevant docs page before guessing an API.

---

## Core v6 pattern

A task is an async generator. It yields a prompt, receives the answer, and yields a reward between `0.0` and `1.0`. Calling the decorated template creates a runnable `Task`.

```python
from hud import Environment

env = Environment(name="letter-count")


@env.template()
async def count_letter(word: str = "strawberry", letter: str = "r"):
	answer = yield f"How many '{letter}'s are in '{word}'? Reply with just the number."
	yield 1.0 if (answer or "").strip() == str(word.count(letter)) else 0.0


tasks = [count_letter(word=w) for w in ("strawberry", "raspberry", "blueberry")]
```

Run it with `hud eval tasks.py claude`. Cite [Quickstart](/v6/start/quickstart) and [Tasks](/v6/reference/tasks).

**Capabilities** give the agent something to act on. Declare them on the environment, and let the agent bring its own tools:

```python
from hud import Environment

env = Environment(name="coder")
env.workspace("/workspace")
```

Supported protocols include `ssh` (shell and files via `env.workspace(root)`), `mcp`, `cdp` (browser), and `rfb` (desktop computer use). Cite [Environments](/v6/reference/environment) and [Capabilities](/v6/reference/capabilities).

### MCP capability (in-process tool server)

Declare tools on a `FastMCP` server, start it in `@env.initialize`, and publish the URL with `env.add_capability(Capability.mcp(...))`. Pair every `@env.initialize` hook with `@env.shutdown` to release the port.

```python
import asyncio
import contextlib
import socket

from fastmcp import FastMCP
from hud import Environment
from hud.capabilities import Capability

server = FastMCP(name="my-env")
env = Environment(name="my-env")
_task: asyncio.Task | None = None


@server.tool
async def do_thing(x: int) -> str:
	return f"result: {x}"


@env.initialize
async def _start() -> None:
	global _task
	if _task is None:
		s = socket.socket()
		s.bind(("", 0))
		port = s.getsockname()[1]
		s.close()
		_task = asyncio.create_task(
			server.run_async(transport="http", host="127.0.0.1", port=port, show_banner=False)
		)
		await asyncio.sleep(0.3)
		env.add_capability(Capability.mcp(name="tools", url=f"http://127.0.0.1:{port}/mcp"))


@env.shutdown
async def _stop() -> None:
	global _task
	if _task is not None:
		_task.cancel()
		with contextlib.suppress(Exception):
			await _task
		_task = None


@env.template()
async def my_task(param: str = "default"):
	answer = yield f"Use the do_thing tool with x=42. Param hint: {param}"
	yield 1.0 if answer and "result: 42" in answer else 0.0
```

The agent sees MCP tools alongside its built-in tools with no extra wiring in the template. Cite [Capabilities](/v6/reference/capabilities).

For model routing and deployment, cite [Agents](/v6/reference/agents) and [Runtimes](/v6/reference/runtime).

---

## Start from an example environment

`hud init` creates a complete environment project. Pass `--template <id>` to select one, or omit it for an interactive picker:

```bash
hud init my-env --template coding
```

Available templates are `coding`, `cua` (computer-use desktop), `argument-hints` (prompt, data-file attachments, and rubric grading), and `blank`. Adapt an existing template instead of starting from an empty file. Cite [Quickstart](/v6/start/quickstart).

---

## Local iteration and process model

`hud eval env.py model` is the primary local test loop. A local MCP environment requires no cloud account, Docker, or SSH setup. Iterate with a fast, cheap model and validate with the target model. CLI agents run until completion or `timeout_seconds` (set via `--config timeout_seconds=1800`).

Each rollout runs in a fresh subprocess, so module-level state resets between tasks. Do not rely on cross-rollout persistence. Always pair `@env.initialize` with `@env.shutdown` so OS resources such as ports and file handles are released cleanly.

## Local to platform

After `hud eval env.py model` passes locally, deploy the environment and sync tasks in two commands:

```bash
hud deploy . --yes                     # Package and deploy the environment on HUD
hud sync tasks my-taskset env.py --yes # Upload tasks from env.py to "my-taskset" (name first, source second)
```

Scale evaluations across models with `group=` to measure reward spread:

```python
from hud import Taskset
from hud.agents import create_agent

taskset = Taskset.from_api("my-taskset")
for model in ["claude-opus-4-8", "claude-sonnet-4-6", "gpt-5.4"]:
	job = await taskset.run(create_agent(model), group=8)
	print(f"{model}: {job.reward:.2f}")
```

Cite [Runtimes](/v6/reference/runtime) and [Agents](/v6/reference/agents).

---

## Containerization checklist

`env.py` runs inside a container during `hud deploy` introspection and every platform job. Three patterns that work locally fail in containers:

**Bind on all interfaces.** `hud serve` defaults to `127.0.0.1`, which is unreachable from outside the container. Pass `--host 0.0.0.0` in the Dockerfile `CMD`:

```dockerfile
CMD ["hud", "serve", "env.py", "--host", "0.0.0.0"]
```

**Install every binary `@env.initialize` needs.** If the hook runs `uv`, `git`, or other CLI tools not present in the base image, install them explicitly in the Dockerfile:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates bubblewrap \
    && rm -rf /var/lib/apt/lists/*
RUN pip install uv
```

`bubblewrap` (`bwrap`) is required for SSH session isolation. Without it, `env.workspace("/workspace")` runs unconfined and logs a warning on every task start.

**Do not assume parent directory depth.** `Path(__file__).parents[2]` fails when `env.py` runs at `/app/env.py` (which has only one parent). Anchor paths from `_HERE` and check existence before using them:

```python
_HERE = Path(__file__).resolve().parent
_local_src = next((p for p in _HERE.parents if (p / "pyproject.toml").exists()), None)
# _local_src is None in a container; fall back to a git URL or skip.
```

Guard all local-only behavior (such as `.env` loading or source-tree detection) behind existence checks rather than fixed directory depth.

---

## Task-quality doctrine

For each trigger below, tell the user what is wrong and cite [Designing tasks for signal](/v6/reference/advice).

### 1. Constant, echo, or shape-only grader (reward hacking)

**Trigger.** A grader returns a constant (`return 1.0`), echoes the answer as a pass, runs `echo PASS`, defaults to pass on crash, or checks only formatting ("did it return a number?") instead of the actual value ("did it return 86?").

**Tell the user.** Optimization will exploit this grader. Anything not rewarded gets ignored, and anything accidentally rewarded gets exploited. Grade substance rather than formatting. Accept equivalent correct formats, and never reward shape alone. The cheapest path that scores without doing the work must sit at or below the score floor.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Resist the cheapest path") and [Graders](/v6/reference/graders).

### 2. All-equal rewards (no within-group spread)

**Trigger.** Every rollout of a task gets the same score (all `0.0` or all `1.0`), or the user evaluates task quality solely by mean reward.

**Tell the user.** GRPO computes advantage as `reward - group_mean`. When every rollout in a group scores identically, advantage is zero and no gradient is produced, regardless of the mean. Trainability requires within-group spread. Run a group (`await Taskset("name", tasks).run(agent, runtime=runtime, group=16)`) and confirm a non-degenerate spread. Saturated all-one tasks waste compute. All-zero tasks at small group sizes may still be learnable at training scale, but inspect them first.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Signal comes from within-group spread").

### 3. Public-benchmark source material (contamination)

**Trigger.** The task builds on a popular public benchmark, a widely scraped repository, or material from pretraining corpora.

**Tell the user.** Pretraining exposure turns capability evaluation into recall, so models score by recognizing the source instead of solving the problem. Prefer proprietary, self-generated, or transformed inputs. Public material works as inspiration (for example, operating a public service to capture fresh logs), not handed to the agent verbatim. Keep real failures and edge cases instead of fabricating clean synthetic data.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Source material that is not memorized").

### 4. Single-shot task (needs multi-step)

**Trigger.** One inference turn produces the deliverable with no investigation or tool use.

**Tell the user.** Single-shot tasks lack the rollout structure RL needs to learn. A training task should require multiple steps, including several observations, tool calls, or turns. Give the agent a capability and a problem that requires combining evidence across observations (see the [ops-diagnostics](/v6/cookbooks/ops-diagnostics) cookbook).

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Make it multi-step").

### 5. Comparing only similar top models (needs a spanning set)

**Trigger.** The user validates a task only against similar frontier models and treats noisy ordering as a broken task.

**Tell the user.** Difficulty is legible only across a wide capability range. Among similarly capable models, ranking differences are mostly noise. Evaluate against a deliberate weak anchor and strong anchor rather than a cluster of frontier models, and record the model and reasoning regime used for calibration.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Difficulty is relative to a specific model").

### 6. Same-shape taskset (needs diversity)

**Trigger.** Every task in the set performs the same operation with different proper nouns.

**Tell the user.** A uniform taskset does not teach general capability, even if individual tasks are solid. Vary failure modes, input sources, deliverable shapes, capabilities exercised, and difficulty distribution (avoiding piles at `0.0` or `1.0`). Size the set to the training budget so the model does not memorize it in the first few steps.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Compose a diverse taskset").

### 7. Answer leakage in the environment or prompt

**Trigger.** The task inputs or prompt give away the answer through a diff or comment naming the bug, grader-only keywords in the prompt, wording that reveals an evaluation, or readable oracle and grading scripts.

**Tell the user.** Investigation tasks must not contain their own answers. Strip root-cause leaks, remove grader-only vocabulary from the prompt (weaving needed context in naturally), avoid eval framing, and keep oracle or grading scripts out of agent-readable paths.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Keep the answer out of the environment").

### 8. Prompt and grader misalignment

**Trigger.** The grader scores work the prompt never requested, the prompt asks for work the grader ignores, or a weaker rollout can outscore a stronger one.

**Tell the user.** Keep prompts and graders aligned so the grader tests what the prompt specifies. Enforce monotonicity so better substantive work never scores lower. Compose graders with `combine` so subscores expose partial credit and catch monotonicity bugs.

**Cite.** [Designing tasks for signal](/v6/reference/advice) ("Align the prompt and the grader") and [Graders](/v6/reference/graders).

---

## Grading quick reference

- Yield a `float` computed from `answer` in plain Python.
- Call async graders (`BashGrader.grade(weight, command=...)` and `LLMJudgeGrader.grade(weight, answer=..., criteria=[...])`) to return a `SubScore`.
- Compose graders with `await combine(...)` (positive weights normalize to `1.0`).
- Declare structured answers with `@env.template(returns=MyModel)` so `answer` arrives as `Answer[T]`.

Cite [Graders](/v6/reference/graders) and [Types](/v6/reference/types).

---

## Verification checklist

- `hud eval env.py claude --model claude-haiku-4-5` runs without errors and returns a non-zero reward.
- All imports resolve against the installed `hud` package.
- The grader's cheapest path scores at or below the floor.
- A group of rollouts shows reward spread.
- The task is multi-step and free of answer leakage.

Inspect completed runs with `hud jobs` and `hud trace`:

```bash
hud jobs list                   # List recent jobs
hud jobs get <job-id>           # List traces in a job (reward, status, error per rollout)
hud trace get <trace-id>        # Render one rollout (agent turns, tool calls, results)
hud trace get <trace-id> --json # Output raw events (pipe to jq for filtering)
```

`hud trace` reads the local trace file written by every run (`~/.hud/traces`, or `HUD_TRACE_DIR`), falling back to the platform API. Cite [CLI](/v6/reference/cli).

Read the reference pages rather than guessing an API:
[Environment](/v6/reference/environment) · [Tasks and Tasksets](/v6/reference/tasks) ·
[Capabilities](/v6/reference/capabilities) · [Agents](/v6/reference/agents) ·
[Graders](/v6/reference/graders) · [Types](/v6/reference/types) ·
[CLI](/v6/reference/cli).
