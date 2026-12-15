# RL environment on Daytona sandboxes

Write your own HUD runtime, build an RL environment, and run evals on it:
every rollout gets its own fresh [Daytona](https://daytona.io) sandbox. One
`env.py` runs locally and on Daytona unchanged.

The task: a small Python file with seeded bugs, graded by whether it passes
its tests. The runtime: `runtime.py`, a provider that builds the environment's
image into a Daytona snapshot, creates a sandbox per rollout, reaches its
control channel over SSH, and deletes the sandbox afterwards. This file is the
whole integration, and the same shape places rollouts on any infrastructure you
can start a container on.

The full measured walkthrough — spin-up ladders to 256 concurrent, warm pools,
and sizing rules — is [the guide on Daytona's docs](https://www.daytona.io/docs/guides/reinforcement-learning/hud-rl-cookbook). The
condensed HUD-side walkthrough is
[on the HUD docs](https://docs.hud.ai/v6/cookbooks/daytona).

| File | Purpose |
|------|---------|
| `env.py` | The environment: a workspace, one task, a grader |
| `runtime.py` | `DaytonaRuntime`: the provider that places each rollout in a sandbox |
| `bugs.py` | 24 deterministic bug variants (4/5/6 broken functions); no function calls another, so each bug fails only its own tests |
| `tasks.py` | Task list for `hud eval` |
| `pool.py` | Warm-pool helpers (create, wait until really full, drop) over Daytona's generated `WarmPoolsApi` client, since the `daytona` SDK has no warm pools; used by `bench/warmpool.py` |
| `snapshot.py` | Content-addressed snapshot naming |
| `bench/` | Repro receipts behind the guide's numbers |

## Setup

```bash
uv sync
hud set HUD_API_KEY=...        # https://hud.ai/project/api-keys
export DAYTONA_API_KEY=...     # https://app.daytona.io
```

`DAYTONA_API_KEY` has to be a real `export`: the Daytona SDK reads the process
environment, not `~/.hud/.env`. `runtime.py` also accepts `DAYTONA_JWT_TOKEN`
with `DAYTONA_ORGANIZATION_ID` in its place; the warm-pool scripts need
`DAYTONA_API_KEY`.

## Run

```bash
hud eval tasks.py claude                                   # one local rollout, no Daytona
PYTHONPATH=. uv run bench/baseline.py --max-concurrent 24  # every variant on Daytona
PYTHONPATH=. uv run bench/reap.py --delete                 # clean up stray sandboxes
```

The agent is Claude Code: the local rollout needs `claude` on your `PATH`, and
`Dockerfile.hud` installs it in the sandbox image.

`DaytonaRuntime` builds the snapshot from `Dockerfile.hud` on first run and
reuses it after. Daytona does not run the image's `CMD` and starts sessions in
`~` rather than its `WORKDIR`, so the runtime starts `hud serve` itself, from
`/app`. Size it with `resources=Resources(cpu=..., memory=...)`; a task
that sets `runtime_config` is refused rather than run without it. Sandboxes
auto-stop after 10 minutes without activity and are deleted when they stop; the
runtime refreshes each one while its rollout runs, so a killed run cannot leave
one billing.

The snapshot name is a hash of every file `Dockerfile.hud` copies in
(`snapshot.py`), so editing the environment mints a new one instead of
silently running the old image.

## `bench/`

Run from this directory with `PYTHONPATH=.`.

| File | Purpose |
|------|---------|
| `baseline.py` | Pass rate across the bug variants, by bug count |
| `run_daytona.py` | One rollout on Daytona, with the spin-up/agent time split |
| `ladder.py`, `ladder_reps.csv` | Concurrency ladder, N up to 256 |
| `warmpool.py`, `warmpool_repro.py` | Warm-pool A/B |
| `reap.py` | Delete stray sandboxes and stale snapshots |

`ladder.py` runs N = 1, 8, 32, 128 by default (`--levels 1,8` overrides) and
writes `ladder.csv` and `ladder.svg`. Its default `--mode infra` spends no
tokens; `--mode rollout` runs real Claude rollouts.

`warmpool.py --n 8` A/Bs a warm pool on this environment's snapshot.
`warmpool_repro.py` stands alone (`uv run bench/warmpool_repro.py`, no
`PYTHONPATH`): it times `daytona.create` one at a time and N at once, each with
and without a warm pool of size N, on a stock Daytona image unless
`--snapshot` names another, and deletes the pool and every sandbox it starts.

`reap.py` lists what it would delete; `--delete` deletes sandboxes made from
this cookbook's snapshots, and `--snapshots` adds every snapshot except the
current one.

## Two things that will bite you

**A warm pool says it's full before it is.** Its `current_size` reports the target
about 12 seconds early. `pool.py` counts actual sandboxes instead — and that
count needs `include_warm=True`, because unclaimed pool members are excluded from
`list_sandboxes` by default. Count the obvious way and you get 0 forever.

**An interrupted run can strand a pool.** A hard kill of a script that created
a warm pool leaves the pool parked. `bench/reap.py` will not
catch it — it calls `AsyncDaytona.list()`, blind to unclaimed pool sandboxes for
the same `include_warm` reason, and it does not delete pools at all. Check after
any interrupted run.
