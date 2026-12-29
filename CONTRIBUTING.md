# Contributing to HUD

The most useful contributions come from using HUD: you were building an environment, running an
eval, or training a model, and something got in the way.

## Issues

We act on problems that happened to you while using HUD. A problem that could affect users in
theory is not enough; tell us how it affected you.

Open a **Bug report** when a run went wrong, or a **Gap** when HUD couldn't do what you needed.
Describe what you were doing and what the problem cost you. If you can, link a public trace of the
run: it shows us exactly what happened, and reports with one are much more likely to be acted on.
When we decide to fix an issue, we label it `actionable`.

Report a security vulnerability [privately](https://github.com/hud-evals/hud-python/security/advisories/new),
not in an issue.

## Pull requests

Outside pull requests must fix an `actionable` issue, or they are closed automatically. Put
`Fixes #<issue>` in the description, keep the change to that issue, and add a test that fails
without the fix when the fix could regress (see [Writing Tests](#writing-tests)).

Open pull requests against `main`, which holds the unreleased 0.7. Released 0.6 versions come from
`release/0.6`, and maintainers carry fixes over to it. Fixes to the 0.6 docs go to `release/0.6`
directly, because `main` does not have those pages.

A change that breaks a released interface adds a row to
[docs/migrating-to-0.7.md](docs/migrating-to-0.7.md).

## Development Setup

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR-USERNAME/hud-python`
3. Install [uv](https://docs.astral.sh/uv/) and set up dev dependencies:
   ```bash
   cd hud-python
   uv sync --all-extras
   ```

## Development Workflow

### Running Tests

CI runs the full suite; locally, run what you touched:

```bash
uv run pytest tests/cli -n auto        # one area, in parallel
uv run pytest -n auto                  # everything not marked e2e
```

Tests that need something outside the process are marked `e2e` and run only when selected. When what
they need is missing, a run that names their mark fails, and any other run skips them:

```bash
uv run pytest -m "e2e and docker"      # a running Docker daemon
uv run pytest -m "e2e and sandbox"     # Linux, root and bubblewrap
```

Maintainers run the ones that need a HUD or Modal account.

### Writing Tests

Write a test only when it would catch a break a user would notice; a change
needs none by default. Drive the SDK as a user does and assert what they see:
reward, status, errors, files, exit codes, and what the HUD platform records.
Fake only what CI cannot run; the fakes and fixture environments live in
`tests/fixtures`, and `tests/conftest.py` wires them in (`services`, `models`,
`hud`, `hud_env`). A regression test must fail with its fix reverted.

[tests/eval/test_rollout.py](tests/eval/test_rollout.py) is a good example to follow.

### Code Quality

```bash
uv run ruff format . --check   # Formatting
uv run ruff check .            # Linting
uv run ty check                # Type checking
uv run lint-imports            # Which hud packages may import which
uv run python scripts/report_names.py origin/main   # Names the change adds and removes
uv run python scripts/check_interfaces.py          # No interface with one implementation
uv run python scripts/check_prose.py               # No comments or long docstrings
```

## Code Style

[AGENTS.md](AGENTS.md) holds the rules for code, comments and tests, for people and coding agents
alike, and [REVIEW.md](REVIEW.md) says what reviewers look for. Code must run on Python 3.12 to 3.15,
and `hud/environment/process_guard.py` on 3.11 too, because the container's own Python runs it.

## Need Help?

Questions about using HUD go to [Discord](https://discord.gg/wkjtmHYYjm).

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
