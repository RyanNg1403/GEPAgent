# CLI & Usage Guide

## Full benchmark reproduction

```bash
uv run gepagent repro tutorbench
uv run gepagent repro ifbench
uv run gepagent repro hover
```

`repro` downloads and splits the public dataset (for HoVer, it also downloads GEPA's 2017 Wikipedia
abstracts, ~608 MB, and indexes them once with BM25), runs `original` and `agentic` with each
benchmark's preset, and evaluates `c0` and both picks on `D_test`.

Runs are written to `runs/<benchmark>/{original,agentic}/` and automatically resume from their
saved state if interrupted. Pass `--dry` to exercise the full loop with fake rollouts and scripted
reflection (no API key required).

## Single-step commands

```bash
# Print a benchmark's exact preset
uv run gepagent settings ifbench --variant agentic

# Run a custom experiment with hyperparameter overrides
uv run gepagent run ifbench --variant agentic --name my-run --set minibatch=10

# Print a run's summary (steps, rollouts, Pareto curve, pick, spend)
uv run gepagent report ifbench my-run

# Score a run's pick against c0 on held-out D_test
uv run gepagent test ifbench my-run
```

## Hyperparameter overrides

Use `--set key=value` (repeatable) with `gepagent run`. Nested settings use dotted names
(`reflection.<key>` or `task.<key>`). Key options:

- `component_selection`: `multi` (default for `agentic`: reflection agent chooses which prompt
  component(s) to edit) or `round_robin` (one component per step in per-candidate round-robin
  order).
- `distinct_sampling`: `true` (default for `agentic`: no duplicate instance IDs across `B_r` and
  `B_a` in a step) or `false`.
- `minibatch_stream`: `shared` (default for `agentic`) or `per_component`.
- `epsilon_dominance`: additive per-instance ε-dominance tolerance (`0.09` on TutorBench, `0.0` on
  IFBench and HoVer).
- `best_mean_probability`: probability `p` of selecting the top candidate by `D_pareto` mean
  (`0.2` for `agentic`, `0.0` for `original`).
- `stall_limit`: consecutive steps without a new best `D_pareto` mean before stopping (`10` for
  `agentic`, `none` for `original`).

Use a shared minibatch stream for the IFBench and HoVer round-robin runs. For TutorBench,
sample from the group that uses the selected prompt. Keep distinct sampling enabled in all three runs.

```bash
uv run gepagent run hover --variant agentic --name agentic-rr \
  --set component_selection=round_robin --set distinct_sampling=true --set minibatch_stream=shared
uv run gepagent run ifbench --variant agentic --name agentic-rr \
  --set component_selection=round_robin --set distinct_sampling=true --set minibatch_stream=shared
uv run gepagent run tutorbench --variant agentic --name agentic-rr \
  --set component_selection=round_robin \
  --set distinct_sampling=true \
  --set minibatch_stream=per_component
```

## Live dashboard

`scripts/dashboard.py` serves a local web dashboard (`http://127.0.0.1:8765`) for inspecting
finished or in-progress runs:

```bash
uv run python scripts/dashboard.py --local --benchmark hover --runs agentic,agentic-round-robin,original
```

## Development checks

```bash
uv run pytest -q
uv run mypy src tests
uv run ruff check src tests scripts
```
