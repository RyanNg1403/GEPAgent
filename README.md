# GEPAgent

GEPA with a reflection agent.

- **Agentic reflection**: instead of one rewrite call, an agent reads the failing rollouts,
  edits the prompt, reruns it on the same instances, then submits.
- **Noise-aware acceptance**: a child is kept only if it beats its parent under a paired t-test
  on instances it has not seen.
- **Memory**: lessons from every verdict carry over to later mutations.
- **Early stop**: the search ends once no new best appears for several mutations in a row,
  well before the budget runs out.
- **Benchmark- and metric-agnostic**: a benchmark plugs in through one adapter; the engine
  only sees prompts and scores.
- **Reproducible**: adapters for TutorBench and IFBench are preset to the exact settings of the
  reported runs.

![Pipeline](docs/figures/pipeline.png)

*The GEPAgent search loop. It differs from original GEPA in the reflection agent, noise-aware
parent choice, acceptance and stopping, and memory.*

![Reflection agent](docs/figures/reflection-agent.png)

*One mutation. Top: original GEPA rewrites the prompt in a single call and judges it on the same
minibatch. Bottom: the GEPAgent agent reads, edits and reruns until it submits, is judged on a
fresh minibatch, and writes the verdict to memory.*

## Results

![Test score, rollouts and cost](docs/figures/results.png)

*Mean score on the test split, rollouts used and cost for each method. The cost includes scoring
the pick on the test split; the TutorBench rollout count for GEPAgent leaves out the final
rescoring of its top three candidates.*

![Best score against rollouts used](docs/figures/convergence.png)

*Best score on the Pareto set as the search spends rollouts. GEPAgent reaches a higher best and
stops early; original GEPA spends its full budget.*

Per-run numbers, 95% intervals and definitions are in [results/](results/README.md). The full
run folders (every rollout and transcript) are in `runs-archive/`. The slides are in [deck/](deck/gepa-deck.html).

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

`repro` downloads and splits the data, runs original GEPA and GEPAgent with the reported
settings, then scores the seed prompt and both picks on the test split. Runs are written to
`runs/<benchmark>/{original,agentic}/`; running it again resumes where it stopped. Add `--dry` to
check the whole pipeline with no API key and no model calls.

Single steps:

```bash
uv run gepagent settings ifbench --variant agentic                 # print a preset
uv run gepagent run ifbench --variant agentic --name my-run --set minibatch=10
uv run gepagent report ifbench my-run
uv run gepagent test ifbench my-run
```
