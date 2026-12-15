# GEPAgent

[GEPA](https://arxiv.org/abs/2507.19457) with a tool-using reflection agent.

- **Multi-component agentic reflection**: instead of one rewrite call on a round-robin module, a
  tool-using agent inspects failing rollouts, chooses which prompt component(s) to edit, reruns
  candidates on the reflection minibatch, and submits once verified.
- **Distinct minibatch sampling**: draws the reflection minibatch (`B_r`) and acceptance minibatch
  (`B_a`) without duplicate instance IDs within a step.
- **Parent selection with ε-dominance**: applies the
  [additive rule of Laumanns et al. (2002), Eq. (6)](https://doi.org/10.1162/106365602760234108)
  per instance (`epsilon_dominance` = 0.09 on TutorBench from repeat-scoring variance; 0 on
  IFBench and HoVer), paired with an independent `best_mean_probability` (`p = 0.2`) of drawing
  the best-mean candidate.
- **Noise-aware acceptance**: a child is kept only if it beats its parent under a one-sided paired
  t-test on a separate acceptance minibatch (`B_a`).
- **Persistent memory**: lessons from every accepted and rejected verdict carry over in
  `MEMORY.md` to later steps.
- **Early stopping**: ends the search once the best `D_pareto` mean stops improving for `K = 10`
  consecutive steps, selecting the candidate with the highest `D_pareto` mean.
- **Benchmark- and metric-agnostic**: each benchmark plugs in through one adapter; TutorBench,
  IFBench, and HoVer are preset to the reported settings.

![Pipeline](docs/figures/pipeline.png)

*The GEPAgent search loop: agentic reflection, ε-dominance parent selection, paired t-test
acceptance on a separate minibatch, persistent memory, and early stopping.*

![Reflection agent](docs/figures/reflection-agent.png)

*One reflection step. The agent reads memory, inspects failing rollouts and prompts, edits one or
more components, replays them on the minibatch, submits for acceptance on `B_a`, and records the
verdict in memory.*

## Results

![Test score, rollouts and search cost](docs/figures/results.png)

*Mean test score (`D_test`), search rollouts, and search API cost across TutorBench, IFBench, and
HoVer.*

![Best score against rollouts used](docs/figures/convergence.png)

*Best `D_pareto` mean as search rollouts accumulate. GEPAgent reaches higher scores earlier and
stops before exhausting the rollout budget.*

Full tables, paired 95% bootstrap intervals, and the round-robin component-selection ablation are
in [results/README.md](results/README.md). Complete run logs (all rollouts, reflection
transcripts, spend logs, and test evaluations) are archived in
[results/runs-archive/](results/runs-archive/). Interactive slides are in
[docs/deck/gepa-deck.html](docs/deck/gepa-deck.html).

## Quickstart

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export OPENAI_API_KEY=...
```

Reproduce a benchmark (downloads/splits public data, runs Original GEPA and GEPAgent, and scores
both picks on `D_test`):

```bash
uv run gepagent repro tutorbench
uv run gepagent repro ifbench
uv run gepagent repro hover
```

Add `--dry` to verify the full pipeline locally with no API key and no model calls. For single-step
CLI commands, hyperparameter overrides (including the round-robin ablation), and the live run
dashboard, see [docs/usage.md](docs/usage.md).

## Acknowledgements

GEPAgent builds on GEPA by Agrawal et al. The Pareto search loop and reflective prompt evolution
originate from their work:

> Lakshya A Agrawal et al. *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement
> Learning.* ICLR 2026. [arXiv:2507.19457](https://arxiv.org/abs/2507.19457)

The benchmark adapters and evaluation metrics build on:

- **TutorBench**: R. S. Srinivasa et al. *TutorBench: A Benchmark To Assess Tutoring Capabilities
  Of Large Language Models.* 2025. [arXiv:2510.02663](https://arxiv.org/abs/2510.02663)
- **IFBench**: Valentina Pyatkin et al. *Generalizing Verifiable Instruction Following.* NeurIPS
  2025 (Datasets and Benchmarks Track). [arXiv:2507.02833](https://arxiv.org/abs/2507.02833)
- **HoVer**: Yichen Jiang et al. *HoVer: A Dataset for Many-Hop Fact Extraction and Claim
  Verification.* Findings of EMNLP 2020. [arXiv:2011.03088](https://arxiv.org/abs/2011.03088)
