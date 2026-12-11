# a-GEPA

Agentic GEPA: reflective prompt evolution where the reflection step is a tool-using agent instead
of a single proposal call. The engine is benchmark- and metric-agnostic: a benchmark plugs in
through one adapter, and the engine only sees instance ids, component prompts and scores in
[0, 1].

Two variants share the same loop:

- **original**: GEPA as published. One proposal call per mutation, strict improvement on the
  minibatch, Pareto-based parent selection.
- **agentic**: the reflector is an agent that reads the minibatch's rollouts, replays the task on
  instances with its draft, edits the prompt and submits it. The child must pass a one-sided
  paired t-test against its parent, parent selection sometimes takes the best-mean candidate,
  and a memory file carries lessons across mutations.

Adapters are included for TutorBench and IFBench, with the exact settings of the reported runs.
Results are in [`results/`](results/README.md), the full run folders in `runs-archive/`, and the
slides in [`deck/`](deck/gepa-deck.html).

| | Seed | Original GEPA | a-GEPA |
| --- | --- | --- | --- |
| TutorBench test score | 0.417 | 0.512 | 0.563 |
| IFBench test score | 0.629 | 0.656 | 0.657 |

## Setup

Python 3.14 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
export OPENAI_API_KEY=...        # only for real runs; dry runs need no key
```

Data and runs go under the working directory, or under `AGEPA_HOME` when it is set:
`data/<benchmark>/` and `runs/<benchmark>/<run>/`.

## Usage

```sh
uv run agepa data build tutorbench                     # download and split
uv run agepa settings tutorbench --variant agentic     # print the preset
uv run agepa run tutorbench --variant agentic --name my-run
uv run agepa run tutorbench --name my-run              # resume; saved settings win
uv run agepa report tutorbench my-run                  # pick, pool, spend
uv run agepa test tutorbench my-run other-run          # seed and each pick on D_test
```

- `--set NAME=VALUE` overrides any setting, nested ones with a dot:
  `--set minibatch=10 --set reflection.tool_call_budget=20 --set task.model=...`.
- `--dry` swaps every model call for a seeded fake task and a scripted reflector, so a whole run
  can be checked without a key or spend.
- `data build --source <folder>` reads already downloaded source files instead of downloading
  them.
- `test` writes `test.json` into the first run's folder. `--limit N` scores only the first N test
  instances, for smoke runs.

Each benchmark has three splits: D_feedback (minibatches the reflector reads), D_pareto (scores
every kept candidate; the final pick is the best mean here) and D_test (held out, used only by
`agepa test`).

## Settings

Every hyperparameter is a field of `Settings` (`src/agepa/domain/settings.py`), with the values
of the reported runs as defaults. The main ones:

| Setting | Meaning |
| --- | --- |
| `minibatch` | instances the reflector sees per mutation |
| `acceptance_minibatch` | unseen instances that decide acceptance; 0 means the same minibatch |
| `acceptance` | `strict` (any gain), `margin` (gain above `acceptance_margin`) or `t_test` |
| `acceptance_alpha` | the t-test's significance level |
| `epsilon`, `top_n` | parent selection: chance of taking one of the `top_n` best-mean candidates instead of a Pareto draw |
| `tie_margin` | scores within this of an instance's best count as best on the Pareto front |
| `rollout_budget`, `stall_limit`, `usd_budget`, `max_steps` | stop rules; the first that fires ends the run |
| `final_top` | rescore the top N candidates on D_pareto before the pick |
| `memory`, `memory_characters` | the agent's memory file and its size cap |
| `reflection.*` | reflector kind and model, tool-call budget, replay limits, prompt length target |
| `task.*` | the benchmark task's models and effort |

`agepa settings <benchmark> --variant <variant>` prints the full preset. Each adapter's
`preset()` holds the exact values used for its reported runs, and a run saves its settings in
its folder.

## Design

```
src/agepa/
  domain/          pure rules: settings, statistics, acceptance, parent selection, stop rules, memory
  application/     the loop, rollout store, sampling, verdicts, test scoring, reflectors, ports
  infrastructure/  OpenAI gateway, pricing, run folders on disk
  adapters/        benchmarks: tutorbench/, ifbench/
  composition.py   builds a run from settings
  cli.py           the agepa command
```

Dependencies point inward: `domain` imports nothing from the other layers, `application` talks to
the outside only through the protocols in `application/ports.py`, and `composition.py` is the one
place that wires concrete classes together.

Patterns:

- **Ports and adapters**: `Benchmark`, `Task` and `ReflectionProfile` are what a benchmark
  provides; `ModelGateway`, `RunRepository`, `Ledger` and `RolloutLog` are what the engine needs
  from the outside.
- **Strategy**: acceptance rules, parent selectors, minibatch samplers, stop rules and reflectors
  (agent, one-shot, scripted) are interchangeable objects chosen from settings.
- **Template Method**: `Optimizer` fixes the loop's steps; the strategies fill them in.
- **Composite**: `FirstOf` combines stop rules; the first that fires names the reason.
- **Registry**: `agepa.adapters.BENCHMARKS` maps a name to its adapter.
- **Test doubles**: dry runs use a seeded fake task and a scripted reflector behind the same
  protocols.

Rollouts are cached by a key built from the instance and the digests of the prompts it uses, so
a child shares every rollout of the components it did not change, and a resumed run repeats no
work.

### Adding a benchmark

Write a class that satisfies `Benchmark` in `application/ports.py`: its splits, its components and
seed prompts, a `Task` that runs and scores one instance, a `ReflectionProfile` that shows
instances and rollouts to the reflector, and a `preset()`. Register it in
`agepa/adapters/__init__.py`. `tests/toy.py` is a minimal example.

## Checks

```sh
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy src scripts tests
```

`scripts/parity.py` replays a saved run of the first implementation through this engine, feeding
it the recorded rollouts and reflection outputs, and compares every mutation, transcript entry,
the final state and the memory file. All four reported runs and both test scorings replay with
no difference.

```sh
uv run python scripts/parity.py run tutorbench agentic <saved run folder>
uv run python scripts/parity.py test tutorbench <folder with test rollouts> <test.json>
```

## Licences

The IFBench and IFTrain verifiers in `src/agepa/adapters/ifbench/_ifbench/` and `_iftrain/` are
vendored from AllenAI's IFBench repository, itself based on Google Research's IFEval code, under
the Apache License 2.0; their copyright headers are kept. TutorBench data is not included; `agepa
data build tutorbench` downloads it from Hugging Face.
