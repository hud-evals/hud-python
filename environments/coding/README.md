# Coding Environment

This environment gives the agent a git repository through an `ssh` workspace and grades its
changes with hidden tests. `hud init` copies this directory as a complete environment project.

## Run the example tasks

The included `flask-4992` and `flask-5063` tasks are instances from
[SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite). Their repository
baselines and reference fixes are included in `flask.bundle`; `tasks.py` contains their prompts,
test patches, test commands, and expected results.

```bash
uv sync --upgrade-package hud
export HUD_API_KEY=your-key-here
uv run python -m hud.eval tasks.py claude --task-ids flask-4992,flask-5063
```

## Adapt the environment

- Set `REPO_URL` or replace `flask.bundle` with the repository to grade.
- Define task rows in `tasks.py`: the prompt, baseline ref, hidden test patch, test path and command,
  and selected fail-to-pass and pass-to-pass JUnit IDs.
- Install repository dependencies in `Dockerfile.hud` so grading does not depend on runtime
  downloads.
- Keep hidden tests and reference fixes outside the baseline exposed to the agent.

The image installs bubblewrap and runs agent shells as UID 1000. `/hud` contains the environment
code and trusted baseline and is readable only by the environment process. The workspace fails
closed if it cannot create its filesystem, process, and network isolation. Direct Docker runs use
HUD's packaged seccomp profile, system-path, and AppArmor settings on a host that allows unprivileged user
namespaces.

## Tests

```bash
uv run pytest tests/ -q
```

The grader and task-row tests run anywhere. The `sandbox` tests cover task reset, hidden tests,
JUnit scoring, grading as the agent's user, and both reference fixes. They need Linux, root,
bubblewrap, and the environment's Python under `/usr`, so they skip elsewhere; run them in the
coding container.

See the [coding-agent cookbook](https://docs.hud.ai/v6/cookbooks/coding-agent) for the grading
lifecycle and a task-authoring walkthrough.
