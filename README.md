# GEPAgent

[GEPA](https://arxiv.org/abs/2507.19457) with a reflection agent.

- **Agentic reflection**: instead of one rewrite call, an agent reads the failing rollouts,
  edits the prompt, reruns it on the same instances, then submits.
- **Noise-aware acceptance**: a child is kept only if it beats its parent under a paired t-test
  on a second minibatch.
- **Memory**: lessons from every verdict carry over to later mutations.
- **Early stop**: the search ends once no new best appears for several mutations in a row,
  well before the budget runs out.
- **Benchmark- and metric-agnostic**: a benchmark plugs in through one adapter; the engine
  only sees prompts and scores.
- **Reproducible**: adapters for TutorBench, IFBench and HoVer are preset to the exact settings
  of the reported runs.

![Pipeline](docs/figures/pipeline.png)

*The GEPAgent search loop. It differs from original GEPA in the reflection agent, noise-aware
parent choice, acceptance and stopping, and memory.*

![Reflection agent](docs/figures/reflection-agent.png)

*One mutation. The agent reads memory, then reads, edits and reruns the prompt on the minibatch
until it submits; the submission is judged on a second minibatch and the verdict goes to memory.*

## Results

![Test score, rollouts and cost](docs/figures/results.png)

*Mean score on the test split, rollouts used and cost for each method. The cost includes scoring
the pick on the test split; the TutorBench rollout count for GEPAgent leaves out the final
rescoring of its top three candidates.*

![Best score against rollouts used](docs/figures/convergence.png)

*Best score on the Pareto set as the search spends rollouts. GEPAgent reaches its best after
fewer rollouts and stops early; original GEPA spends its full budget.*

Per-run numbers, 95% intervals and definitions are in [results/](results/README.md). The full
run folders (every rollout and transcript) are in [results/runs-archive/](results/runs-archive/).
The slides are in [docs/deck/](docs/deck/gepa-deck.html).

## Reproduce

Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
export OPENAI_API_KEY=...
```

Pick the benchmark with the first argument:

```bash
uv run gepagent repro tutorbench
```

```bash
uv run gepagent repro ifbench
```

```bash
uv run gepagent repro hover
```

`repro` downloads and splits the data from its public source (for HoVer, also GEPA's 2017
Wikipedia abstracts, 608 MB, indexed once with BM25), runs original GEPA and GEPAgent with the
reported settings, then scores the seed prompt and both picks on the test split. Runs are written
to `runs/<benchmark>/{original,agentic}/`; running it again resumes where it stopped. Add `--dry`
to check the whole pipeline with no API key and no model calls.

Single steps:

```bash
uv run gepagent settings ifbench --variant agentic                 # print a preset
uv run gepagent run ifbench --variant agentic --name my-run --set minibatch=10
uv run gepagent report ifbench my-run
uv run gepagent test ifbench my-run
```

For a new run, add `--set distinct_sampling=true` to `gepagent run` to draw each instance
at most once across the reflection and acceptance minibatches of a step. This applies to both
shared and per-component streams. The default is `false`, matching the archived runs, where a
draw spanning two shuffled passes can repeat an instance. Resumed runs use their saved settings.

## Acknowledgements

GEPAgent builds on GEPA by Agrawal et al. The search loop, Pareto-based parent choice and
reflective prompt mutation all come from their work:

> Lakshya A Agrawal et al. *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement
> Learning.* ICLR 2026. [arXiv:2507.19457](https://arxiv.org/abs/2507.19457)
