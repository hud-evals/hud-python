# Argument Hints Environment

A minimal environment showing what `x-hud-hint` annotations do: `prompt`
renders as a text box, `attachments` as a data-file picker, and `criteria`
as a table of grading rows — so a task is fully creatable from the console
without reading this code.

```bash
uv sync
export HUD_API_KEY=your-key-here
uv run python -m hud.eval tasks.py claude
```

`env.py` defines one `review_files` template: it stages the referenced data
files into `/workspace/files`, hands the agent a shell and the prompt, and
passes the criteria straight to `LLMJudgeGrader`. A file the platform mounted
under `/data/files/<file id>/` is copied from there; any other file is
downloaded from the HUD API. Downloads and grading use `HUD_API_KEY` from the
environment: for hosted runs, add an API key as a personal secret in
**Settings → Secrets**; for local runs, set it before starting the environment.
